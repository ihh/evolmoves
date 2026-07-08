/**
 * ledger-handlers.ts — the EvolBrew ledger server's endpoint logic as PURE functions over a {@link StoragePort}
 * (doc/plans/ledger-server.md §5).  Each is a future Lambda: `handler(store, input, now) → output`, with the
 * clock injected (`now`) so they stay deterministic + unit-testable and the Express/Lambda shell supplies
 * `Date.now()`.  Crypto is reused from `./block` + `./identity`; reputation from `./reputation`.
 */
import { hexToBytes, utf8ToBytes, randomBytes, bytesToHex } from '@noble/hashes/utils.js';
import { type SignedBlock, type KeyClaim, type LedgerTier, blockId, verifyBlock, verifyKeyClaim, linksTo } from './block';
import { verifyBytes } from './identity';
import type { StoragePort, BlockRecord } from './storage';
import { computeReputation, type Endorsement } from './reputation';

// --- submitManifest: anyone who signs may post a problem ---

export interface ManifestInput {
    manifest: string; manifestId: string; ownerPubkey: string; ownerSig: string; epochSize: number; email?: string;
    tier?: LedgerTier;                                    // default 'wasm-f64' (bit-exact); 'gpu-f32' = statistical
}

const VALID_TIERS: LedgerTier[] = ['wasm-f64', 'gpu-f32'];

/** Verify the owner's signature over the manifestId, mint the two capability URLs, then store (idempotent —
 *  a re-submit returns the existing tokens rather than minting new ones). */
export async function submitManifest(store: StoragePort, input: ManifestInput, now: number): Promise<{ ok: boolean; reason?: string; dataUrl?: string; boardUrl?: string }> {
    let ok = false;
    try { ok = verifyBytes(hexToBytes(input.ownerPubkey), hexToBytes(input.ownerSig), utf8ToBytes(input.manifestId)); } catch { /* bad hex */ }
    if (!ok) return { ok: false, reason: 'invalid owner signature' };
    if (input.epochSize <= 0) return { ok: false, reason: 'epochSize must be positive' };
    const tier: LedgerTier = input.tier ?? 'wasm-f64';    // default bit-exact; chains are single-tier + immutable
    if (!VALID_TIERS.includes(tier)) return { ok: false, reason: `unknown tier: ${tier}` };
    const existing = await store.getManifest(input.manifestId);
    if (existing) return { ok: true, dataUrl: `/data/${existing.dataToken}`, boardUrl: `/board/${existing.boardToken}` };
    const dataToken = bytesToHex(randomBytes(24)), boardToken = bytesToHex(randomBytes(24));   // unguessable capabilities
    await store.putManifest({ ...input, tier, createdAt: now, dataToken, boardToken });
    return { ok: true, dataUrl: `/data/${dataToken}`, boardUrl: `/board/${boardToken}` };
}

// --- capability-URL views: two independently-shareable unguessable surfaces per manifest ---

/** The DATA view (share the data URL to reveal the sequences + results): manifest content + its blocks. Never
 *  leaks the capability tokens; a board token cannot open it (kind check). */
export async function getData(store: StoragePort, token: string): Promise<{ ok: boolean; reason?: string; manifestId?: string; manifest?: string; epochSize?: number; blocks?: unknown[] }> {
    const found = await store.getManifestByToken(token);
    if (!found || found.kind !== 'data') return { ok: false, reason: 'not found' };
    const blocks = (await store.listBlocksByManifest(found.manifest.manifestId))
        .map((b) => ({ blockId: b.blockId, chainId: b.block.chainId, height: b.block.height, nextStateHash: b.block.nextStateHash, tier: b.block.tier }));
    return { ok: true, manifestId: found.manifest.manifestId, manifest: found.manifest.manifest, epochSize: found.manifest.epochSize, blocks };
}

/** The BOARD view (share the board URL to reveal WHO contributed): per-manifest discovery/confirmation counts
 *  by signer. A data token cannot open it. */
export async function getBoard(store: StoragePort, token: string): Promise<{ ok: boolean; reason?: string; manifestId?: string; contributors?: { signer: string; discoveries: number; confirmations: number }[] }> {
    const found = await store.getManifestByToken(token);
    if (!found || found.kind !== 'board') return { ok: false, reason: 'not found' };
    const tally = new Map<string, { discoveries: number; confirmations: number }>();
    const bump = (s: string, k: 'discoveries' | 'confirmations') => { const t = tally.get(s) ?? { discoveries: 0, confirmations: 0 }; t[k]++; tally.set(s, t); };
    for (const b of await store.listBlocksByManifest(found.manifest.manifestId)) {
        bump(b.firstPoster, 'discoveries');
        for (const c of b.confirmers) bump(c.signer, 'confirmations');
    }
    const contributors = [...tally.entries()].map(([signer, t]) => ({ signer, ...t })).sort((a, b) => (b.discoveries + b.confirmations) - (a.discoveries + a.confirmations));
    return { ok: true, manifestId: found.manifest.manifestId, contributors };
}

// --- postBlock: verify, link, dedup, first-poster (anti-poaching) ---

export type PostResult = { status: 'discovery' | 'confirmation' | 'rejected'; reason?: string; blockId?: string };

export async function postBlock(store: StoragePort, signed: SignedBlock, now: number): Promise<PostResult> {
    if (!verifyBlock(signed)) return { status: 'rejected', reason: 'invalid signature' };
    const manifest = await store.getManifest(signed.manifestHash);
    if (!manifest) return { status: 'rejected', reason: 'unknown manifest' };
    if (signed.tier !== manifest.tier) return { status: 'rejected', reason: `tier mismatch: block '${signed.tier}' ≠ chain '${manifest.tier}'` };
    // linkage: genesis (height 0) needs no parent; otherwise a same-chain height-1 parent must link to it.
    if (signed.height > 0) {
        const parents = (await store.listBlocksByManifest(signed.manifestHash))
            .filter((b) => b.block.chainId === signed.chainId && b.block.height === signed.height - 1);
        if (!parents.some((p) => linksTo(p.block, signed))) return { status: 'rejected', reason: 'no linking parent' };
    }
    // Retain this post's provenance attestation (if any) so a transition confirmed on several platforms keeps
    // every platform's (codeHash, platform) — cross-implementation concordance + GPU/OS forensic grouping.
    const attestation = (signed.codeHash !== undefined && signed.platform !== undefined)
        ? { codeHash: signed.codeHash, platform: signed.platform } : undefined;
    const id = blockId(signed);
    const existing = await store.getBlock(id);
    if (existing) {
        // dedup: the discoverer keeps first-poster credit; a DIFFERENT signer becomes a concordant confirmer.
        // Copying a freshly-posted block off the feed therefore earns only a confirmation edge, never discovery.
        if (signed.signer !== existing.firstPoster) await store.addConfirmer(id, signed.signer, now, attestation);
        return { status: 'confirmation', blockId: id };
    }
    // The discoverer's own attestation rides on the stored `block` (block.codeHash / block.platform).
    await store.putBlock({ block: signed, blockId: id, firstPoster: signed.signer, firstPostedAt: now, confirmers: [] });
    return { status: 'discovery', blockId: id };
}

// --- postKeyClaim: the ONE consolidation endpoint (mutual, both signatures required) ---

export async function postKeyClaim(store: StoragePort, claim: KeyClaim, now: number): Promise<{ ok: boolean; reason?: string }> {
    if (!verifyKeyClaim(claim)) return { ok: false, reason: 'invalid mutual key-claim (both signatures required)' };
    await store.putKeyClaim({ claim, createdAt: now });
    return { ok: true };
}

// --- getWork: the scheduler (earliest under-confirmed, prefer-short chain, cooldown) ---

export interface SchedulerOpts { threshold: number; cooldownMs: number }
export interface WorkItem {
    chainId: string;                                     // 'new' ⇒ the client seeds a fresh chain (genesis)
    task: 'confirm' | 'extend';
    height: number;
    targetBlockId?: string;                              // the block to reproduce (confirm task)
    parentStateHash?: string;                            // resume point: run N iters from this state ...
    parentSeed?: string;                                 // ... with this RNG state
}

/** Serve the deepest workable point: the shortest chain's EARLIEST under-confirmed block (to confirm), or its
 *  tip (to extend once fully confirmed), skipping anything touched within the cooldown so volunteers don't
 *  collide.  Returns `chainId:'new'` when there is no manifest work yet (seed a genesis). */
export async function getWork(store: StoragePort, manifestId: string, opts: SchedulerOpts, now: number): Promise<WorkItem | null> {
    const manifest = await store.getManifest(manifestId);
    if (!manifest) return null;
    const gpuChain = manifest.tier === 'gpu-f32';         // GPU: nothing is confirmable by re-run ⇒ just extend the frontier
    const byChain = new Map<string, BlockRecord[]>();
    for (const b of await store.listBlocksByManifest(manifestId)) {
        (byChain.get(b.block.chainId) ?? byChain.set(b.block.chainId, []).get(b.block.chainId)!).push(b);
    }
    if (byChain.size === 0) return { chainId: 'new', task: 'extend', height: 0 };   // no chains yet ⇒ seed one

    const lastTouch = (b: BlockRecord) => Math.max(b.firstPostedAt, ...b.confirmers.map((c) => c.postedAt), 0);
    const isConfirmed = gpuChain
        ? async () => true                                // no confirmation possible ⇒ every block "done", extend the tip
        : async (b: BlockRecord) => {
            let sum = 0;
            for (const s of [b.firstPoster, ...b.confirmers.map((c) => c.signer)]) sum += await store.getReputation(s);
            return sum >= opts.threshold;
        };
    // prefer the shortest chain
    const chains = [...byChain.entries()]
        .map(([id, bs]) => ({ id, bs: bs.sort((x, y) => x.block.height - y.block.height) }))
        .sort((a, b) => a.bs.length - b.bs.length);

    for (const { id, bs } of chains) {
        let allConfirmed = true;
        for (const b of bs) {                            // walk from genesis: earliest under-confirmed wins
            if (await isConfirmed(b)) continue;
            allConfirmed = false;
            if (lastTouch(b) <= now - opts.cooldownMs) {
                return { chainId: id, task: 'confirm', height: b.block.height, targetBlockId: b.blockId, parentStateHash: b.block.prevStateHash, parentSeed: b.block.seedIn };
            }
            break;                                       // under-confirmed but hot ⇒ try the next chain
        }
        if (allConfirmed) {                              // fully confirmed ⇒ extend the tip
            const tip = bs[bs.length - 1];
            if (lastTouch(tip) <= now - opts.cooldownMs) {
                return { chainId: id, task: 'extend', height: tip.block.height + 1, parentStateHash: tip.block.nextStateHash, parentSeed: tip.block.seedOut };
            }
        }
    }
    return null;                                          // all work is within cooldown; ask again shortly
}

// --- recomputeReputation: build the endorsement graph, run the anchored PageRank, persist ---

/** Each concordant confirmer of a block endorses its discoverer (edge confirmer→firstPoster).  Consolidates
 *  mutually-claimed keys, runs {@link computeReputation}, and writes each signer's per-representative rank. */
export async function recomputeReputation(store: StoragePort, anchors: Map<string, number>, now: number): Promise<number> {
    const blocks = await store.listAllBlocks();
    const signers = new Set<string>(anchors.keys());
    const edges: Endorsement[] = [];
    for (const b of blocks) {
        signers.add(b.firstPoster);
        // Only BIT-EXACT (wasm-f64) concordance is a verifiable endorsement; GPU blocks carry none (they are
        // never byte-identical, so they have no confirmers anyway — this makes the CPU-only graph explicit).
        if (b.block.tier !== 'wasm-f64') continue;
        for (const c of b.confirmers) { signers.add(c.signer); edges.push({ from: c.signer, to: b.firstPoster, weight: 1 }); }
    }
    const claims = (await store.listKeyClaims()).filter((k) => verifyKeyClaim(k.claim)).map((k) => ({ a: k.claim.home, b: k.claim.ephemeral }));
    const { reputation, representative } = computeReputation([...signers], edges, claims, anchors);
    const recs = [...signers].map((s) => ({ signerId: s, reputation: reputation.get(representative.get(s) ?? s) ?? 0, updatedAt: now }));
    await store.putReputations(recs);
    return recs.length;
}

// --- getLeaderboard: signers by reputation, high first, per tier ---

/** `repCpu` is the stored bit-exact EigenTrust; `repGpu = alphaGpu·repCpu` is the discounted key-linked
 *  transfer that trusts a signer's GPU output in proportion to their verifiable CPU work (no GPU-derived term,
 *  since GPU work is unverifiable). See doc/plans/ledger-server.md §9, `\secref{ledgertiers}`. */
export async function getLeaderboard(store: StoragePort, alphaGpu = 0.5): Promise<{ signerId: string; repCpu: number; repGpu: number }[]> {
    const signers = new Set<string>();
    for (const b of await store.listAllBlocks()) { signers.add(b.firstPoster); for (const c of b.confirmers) signers.add(c.signer); }
    const rows = await Promise.all([...signers].map(async (s) => { const repCpu = await store.getReputation(s); return { signerId: s, repCpu, repGpu: alphaGpu * repCpu }; }));
    return rows.sort((a, b) => b.repCpu - a.repCpu);
}
