/**
 * rank.ts — the EvolBrew ledger's contributor RANK: a pure, deterministic function of the ledger state that
 * LAYERS on the existing EigenTrust reputation (`./reputation`).  Where reputation answers "how trusted is this
 * signer" (anchored PageRank on the proof-of-work endorsement graph), rank answers "how much VERIFIED
 * contribution has this signer banked" — trust × work — and is **forfeited on burn** (roadmap
 * `doc/archive/evolbrew-roadmap.md` "Rank formula — verified useful work, forfeit-on-burn, discounted by any
 * fraud found"; the Sybil property is that rank is tied to accrued verified work under a key, so abandoning a
 * burned key throws that work away rather than dodging a reputation hit).
 *
 *   rank(cluster) = reputation(cluster) · verifiedWork(cluster) · burnPenalty^(#burns on the cluster)
 *
 * - **reputation** is the stored anchored-EigenTrust value (per consolidated key-cluster).
 * - **verifiedWork** is the MCMC iterations (`steps`) a signer has banked as VERIFIED useful work — the useful
 *   work IS the sampling.  A `wasm-f64` block's `steps` are credited to every CONFIRMER (they reproduced the
 *   transition — a proof-of-work re-run) and to the DISCOVERER once the block has ≥1 concordant confirmer
 *   (i.e. once it is verified).  An unconfirmed discovery banks nothing (so spamming discoveries earns no
 *   rank), and an unverifiable `gpu-f32` block banks nothing (mirroring the reputation graph, which drops
 *   non-bit-exact blocks) — only VERIFIED work accrues.
 * - **forfeit-on-burn**: a burn event (the dispute/bisection fraud-proof protocol — OUT OF SCOPE here — records
 *   a caught invalid/dishonest block by a signer) multiplies the whole cluster's rank by `burnPenalty` per
 *   burn.  The default `burnPenalty = 0` makes a single burn a TOTAL forfeit (the roadmap's "forfeited-on-
 *   burn"); a value in (0,1) makes a burn a partial discount ("discounted by any fraud found").  Consolidating
 *   a burned key into a cluster burns the cluster — you cannot cross-sign your way out of a burn.
 *
 * The product structure is the point: reputation without verified work → 0 rank (a trusted key that has done
 * nothing ranks nothing); verified work without trust (a closed Sybil ring with ~0 anchor inflow → ~0
 * reputation) → ~0 rank.  Pure + I/O-free, so the read route + a periodic recompute are thin wrappers over it.
 */
import { consolidateKeys } from './reputation';
import { verifyKeyClaim } from './block';
import { Util } from '../mathutil';
import type { StoragePort, BlockRecord, BurnRecord } from './storage';

/** A recorded burn: signer `s` was caught contributing an invalid/dishonest block (the fraud-proof that
 *  produces one is the deferred dispute/bisection protocol).  `blockId`/`reason` are provenance only — the
 *  rank formula keys solely on `signer` (via its cluster). */
export type BurnEvent = Pick<BurnRecord, 'signer'> & Partial<BurnRecord>;

export interface RankOptions {
    /** Per-burn multiplier applied to a contributor cluster's rank.  Default `0` ⇒ one burn TOTALLY forfeits
     *  accrued rank (the roadmap's "forfeited-on-burn").  A value in `(0,1)` makes a burn a partial discount
     *  ("discounted by any fraud found") — e.g. `0.1` retains a tenth of rank per burn. */
    burnPenalty?: number;
}

/**
 * Verified useful work per signer, in MCMC iterations (`steps`).  Iterates the blocks ONCE:
 *  - a `wasm-f64` block credits its `steps` to every confirmer (each reproduced the transition), and
 *  - credits its `steps` to the discoverer IFF it has ≥1 concordant confirmer (it is then verified).
 * `gpu-f32` blocks are unverifiable ⇒ credit nothing (consistent with the reputation graph).  Pure; the input
 * order does not affect the result (accumulation is commutative).
 */
export function verifiedWork(blocks: BlockRecord[]): Map<string, number> {
    const work = new Map<string, number>();
    const add = (s: string, n: number) => work.set(s, (work.get(s) ?? 0) + n);
    for (const b of blocks) {
        if (b.block.tier !== 'wasm-f64') continue;          // only bit-exact work is verifiable
        const steps = b.block.steps;
        if (b.confirmers.length >= 1) add(b.firstPoster, steps);   // discovery is verified once ≥1 confirmer
        for (const c of b.confirmers) add(c.signer, steps);        // each confirmer did the re-run
    }
    return work;
}

/**
 * Rank per consolidated cluster (the representative key), given the stored per-cluster `reputation`, the
 * `representative` map (signer → cluster rep, from {@link consolidateKeys}), the per-signer `work`, and the
 * `burns`.  `reputation` is expected keyed by representative; `work` is keyed by raw signer and aggregated by
 * cluster here.  Deterministic + pure.
 */
export function computeRanks(
    reputation: Map<string, number>,
    representative: Map<string, string>,
    work: Map<string, number>,
    burns: BurnEvent[],
    opts: RankOptions = {},
): Map<string, number> {
    const burnPenalty = opts.burnPenalty ?? 0;
    const canon = (k: string) => representative.get(k) ?? k;
    const workByRep = new Map<string, number>();
    for (const [k, w] of work) { const r = canon(k); workByRep.set(r, (workByRep.get(r) ?? 0) + w); }
    const burnsByRep = new Map<string, number>();
    for (const b of burns) { const r = canon(b.signer); burnsByRep.set(r, (burnsByRep.get(r) ?? 0) + 1); }
    const reps = new Set<string>([...reputation.keys(), ...workByRep.keys(), ...burnsByRep.keys()]);
    const ranks = new Map<string, number>();
    for (const r of reps) {
        const rep = reputation.get(r) ?? 0;
        const w = workByRep.get(r) ?? 0;
        const nBurn = burnsByRep.get(r) ?? 0;
        const forfeit = nBurn > 0 ? Util.pow(burnPenalty, nBurn) : 1;   // 0^n = 0 (n≥1) ⇒ total forfeit by default (Util seam)
        ranks.set(r, rep * w * forfeit);
    }
    return ranks;
}

/** One leaderboard row: a signer, its cluster representative, and the cluster's reputation / verified work /
 *  burned flag / rank (the rank is the CLUSTER's — every member of a cross-signed cluster shares it). */
export interface RankRow {
    signerId: string;
    representative: string;
    reputation: number;
    work: number;
    burned: boolean;
    rank: number;
}

/** Read the ledger state and compute every seen signer's rank (a pure read over stored blocks + reputation +
 *  key-claims + burns — the recompute-reputation cron pattern applied to rank).  Sorted rank-desc, then by
 *  signer id for a stable/deterministic order. */
export async function getRankboard(store: StoragePort, opts: RankOptions = {}): Promise<RankRow[]> {
    const blocks = await store.listAllBlocks();
    const work = verifiedWork(blocks);
    const claims = (await store.listKeyClaims()).filter((k) => verifyKeyClaim(k.claim)).map((k) => ({ a: k.claim.home, b: k.claim.ephemeral }));
    const representative = consolidateKeys(claims);
    const burns = await store.listBurns();
    const canon = (k: string) => representative.get(k) ?? k;

    const signers = new Set<string>();
    for (const b of blocks) { signers.add(b.firstPoster); for (const c of b.confirmers) signers.add(c.signer); }
    for (const bn of burns) signers.add(bn.signer);

    const reputation = new Map<string, number>();           // per-rep stored reputation (members share it)
    for (const s of signers) reputation.set(canon(s), await store.getReputation(s));

    const ranks = computeRanks(reputation, representative, work, burns, opts);
    const rows: RankRow[] = [...signers].map((s) => ({
        signerId: s,
        representative: canon(s),
        reputation: reputation.get(canon(s)) ?? 0,
        work: work.get(s) ?? 0,
        burned: burns.some((bn) => canon(bn.signer) === canon(s)),
        rank: ranks.get(canon(s)) ?? 0,
    }));
    return rows.sort((a, b) => b.rank - a.rank || (a.signerId < b.signerId ? -1 : a.signerId > b.signerId ? 1 : 0));
}

/** Rank of ONE signer (the `/rank?signer=` read route).  Returns zeros for a never-seen signer (rank 0 is a
 *  valid answer — not a 404). */
export async function getRank(store: StoragePort, signer: string, opts: RankOptions = {}): Promise<RankRow> {
    const board = await getRankboard(store, opts);
    return board.find((r) => r.signerId === signer)
        ?? { signerId: signer, representative: signer, reputation: 0, work: 0, burned: false, rank: 0 };
}
