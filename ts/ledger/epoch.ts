/**
 * Resumable, verifiable-ledger CHECKPOINT + EPOCH runner.
 *
 * A run is a CHAIN of fixed-size EPOCHS.  Each epoch runs exactly N MCMC iterations from the
 * current `{ state, rngState }` and produces the next `{ state', rngState' }` PLUS a signed-content
 * ledger block (`ts/ledger/block.ts`) that hashes the whole transition.  Because the checkpoint
 * carries the EXACT MT19937 stream position (`ts/rng.ts` `MTState`), "Run N more" resumes bit-for-bit:
 * two epochs of N resumed through a serialized checkpoint reproduce a single 2N continuous run
 * byte-for-byte.  That exact-resume equivalence is what makes the block chain VERIFIABLE — an auditor
 * re-runs an epoch's N steps from `seedIn` and must reproduce the committed `nextStateHash`/`seedOut`.
 *
 * The checkpoint IS the manifest's resumable tail:
 *   - `state` / `extra` / `rngState` — the current resumable position ("run N more" starts here);
 *   - `blockHash[]` — one `blockId` per completed epoch, a HASH CHAIN (block i+1's `prevStateHash`
 *     equals block i's `nextStateHash`); grows by one per "Run N more";
 *   - `blockState[]` — parallel to `blockHash[]`, the actual `History` at each epoch boundary (a
 *     thinned trace, thinning = N).  `H(blockState[i])` equals the state hash committed in
 *     `blockHash[i]`, so the trace is SELF-VERIFYING against the signed chain.
 *   - `blocks[]` — the full `BlockClaim` per epoch (needed to check `linksTo` + to sign/post later).
 *
 * Epoch size N is IMMUTABLE for a chain (pinned at genesis).  Genesis (epoch 0) anchors on `H(M)`
 * (the manifest, which covers the inline data) via `manifestHash` and on `H(genesis state)` via the
 * first block's `prevStateHash`.
 */
import type { History } from '../history';
import type { Alphabet } from '../sequence';
import { historyToCigarTree, cigarTreeToHistory } from '../cigartree';
import {
    serializeExtra, deserializeExtra, emptyExtraState,
    type StateSlot, type ChainState,
} from '../priors';
import { type MTState, mtStateToHex, mtStateFromHex, checkpointMTRNG } from '../rng';
import { runMCMC, type MCMCConfig, type MCMCResult } from '../mcmc-runner';
import { hashChainState } from './state-digest';
import { type BlockClaim, type LedgerTier, blockId, linksTo } from './block';
import { manifestDigest } from './transition';

/**
 * A resumable ledger checkpoint — the initial condition PLUS, after running, the resumable state and
 * the signed epoch chain.  See the module doc for the field roles.
 */
export interface LedgerCheckpoint {
    /** Chain identity — the seed (each seed is an independent parallel chain). */
    chainId: string;
    /** H(M) — the manifest hash (pins model + inline data + tier constraints). */
    manifestHash: string;
    /** N — the immutable epoch size (every "Run N more" runs exactly this many iterations). */
    epochSize: number;
    /** Execution tier the epochs run under (`wasm-f64` = bit-exact & re-runnable). */
    tier: LedgerTier;
    /** Number of completed epochs = `blocks.length` = `blockHash.length` = `blockState.length`. */
    height: number;
    // --- resumable current position ("run N more" starts from here) ---
    /** Current history (== `blockState[height-1]`, or the genesis history at height 0). */
    state: History;
    /** Current sampled `ChainState.extra` (owned slots).  `tree.*` ephemeral mirror slots are
     *  excluded (regenerated deterministically from `history.branchLength` on resume — exactly the
     *  fs-snapshot codec), so a resume re-seeds no term ⇒ consumes no RNG ⇒ stays bit-identical. */
    extra: Map<string, StateSlot>;
    /** Exact MT19937 stream position — the next epoch's `seedIn`. */
    rngState: MTState;
    /** Per-move adaptation state (step sizes, round-robin cursors, running sufficient stats) — the
     *  kernel-side analogue of `extra`.  Fed back as the next epoch's `MCMCConfig.resumeMoveState` so
     *  adaptation continues bit-for-bit across a resume.  `Record<opKey, blob>`, keyed `${termName}.${op.name}`;
     *  empty when no move adapts. */
    moveState: Record<string, unknown>;
    // --- the signed epoch chain (parallel arrays, length == height) ---
    /** Full per-epoch `BlockClaim` (for `linksTo` + signing/posting). */
    blocks: BlockClaim[];
    /** `blocks.map(blockId)` — the compact hash chain. */
    blockHash: string[];
    /** Per-epoch boundary `History` (the thinned trace, thinning = N). */
    blockState: History[];
}

/** Inputs that pin a chain at GENESIS (before any epoch runs). */
export interface GenesisSpec {
    /** The run manifest (hashed into `manifestHash`; covers model + inline data). */
    manifest: unknown;
    /** N — the immutable epoch size. */
    epochSize: number;
    /** Fresh MT19937 seed for the chain's RNG. */
    seed: number;
    /** Execution tier (default `'wasm-f64'` — the bit-exact audit tier). */
    tier?: LedgerTier;
    /** Chain identity (default `String(seed)`). */
    chainId?: string;
    /** The genesis history (the initial condition). */
    initialHistory: History;
    /** Seeded genesis `extra` (owned slots), if the caller pre-seeded them (e.g. the run-analysis
     *  path walks `sampleInitial`).  Default empty — the first epoch seeds any term slots itself
     *  (deterministically, from the chain RNG). */
    initialExtra?: Map<string, StateSlot>;
}

/** Drop the ephemeral, system-managed `tree.*` mirror slots — exactly the fs-snapshot codec
 *  (`writeSnapshotAsync`): they are regenerated from `history.branchLength` on resume with no RNG,
 *  so excluding them keeps a resume bit-identical AND avoids relying on a `tree.*` slot codec. */
export function persistableExtra(extra: Map<string, StateSlot>): Map<string, StateSlot> {
    const out = new Map<string, StateSlot>();
    for (const [k, v] of extra) if (!k.startsWith('tree.')) out.set(k, v);
    return out;
}

/** The canonical committed hash of an epoch-boundary state (`H(state)`), the value a block's
 *  `prevStateHash` / `nextStateHash` reference.  A thin wrapper over `hashChainState` that accepts a
 *  bare `History` (the `blockState[]` element) plus its boundary `extra` (empty for base TKF92). */
export function checkpointStateHash(history: History, alphabet: Alphabet, extra?: Map<string, StateSlot>): string {
    const state: ChainState = { history, extra: extra ?? emptyExtraState() };
    return hashChainState(state, alphabet);
}

/** Build the GENESIS checkpoint (height 0, no epochs yet).  Its RNG is a fresh `checkpointMTRNG(seed)`
 *  — bit-identical to the runner's `seededRNG(seed)` fresh path. */
export function genesisCheckpoint(spec: GenesisSpec): LedgerCheckpoint {
    return {
        chainId: spec.chainId ?? String(spec.seed),
        manifestHash: manifestDigest(spec.manifest),
        epochSize: spec.epochSize,
        tier: spec.tier ?? 'wasm-f64',
        height: 0,
        state: spec.initialHistory,
        extra: persistableExtra(spec.initialExtra ?? emptyExtraState()),
        rngState: checkpointMTRNG(spec.seed).saveState(),
        moveState: {},                    // no adaptation yet at genesis
        blocks: [],
        blockHash: [],
        blockState: [],
    };
}

/**
 * Run ONE epoch: exactly `cp.epochSize` iterations from `{ cp.state, cp.rngState, cp.extra }`, then
 * append the committed block + boundary state.  Returns the NEXT checkpoint (height + 1) AND the raw
 * `MCMCResult` (so a caller can compound the epoch's thinned `sampledHistories` into a growing trace);
 * `cp` is not mutated.
 *
 * `baseConfig` is the chain's full `MCMCConfig` (params, moveWeights, priorTerms, seed, …); the epoch
 * overrides only the resume + iteration-count fields.  Determinism guards (`burnIn: 0`,
 * `adaptMoveWeights: false`, `resumeIter: 0`) keep every epoch a clean fixed-N advance — no
 * iteration-index-dependent behaviour, so N + N == 2N bit-for-bit.  Sampled-history recording is left
 * to `baseConfig` (a pure sink — it never affects the trajectory or the RNG).
 */
export async function runEpoch(
    cp: LedgerCheckpoint,
    baseConfig: MCMCConfig,
    alphabet: Alphabet,
): Promise<{ checkpoint: LedgerCheckpoint; result: MCMCResult }> {
    const prevStateHash = checkpointStateHash(cp.state, alphabet, cp.extra);
    const seedIn = mtStateToHex(cp.rngState);

    const epochConfig: MCMCConfig = {
        ...baseConfig,
        alphabet,
        numIterations: cp.epochSize,
        resumeIter: 0,
        // Resume the EXACT RNG stream position (the previous epoch's seedOut) — the bit-exact path.
        resumeRngState: cp.rngState,
        resumeRngCallCount: 0,
        // Resume each move's adaptation/cursor state (the kernel-side analogue of resumeExtra) so
        // propose-mutated state (e.g. dynfield's round-robin cursor) continues bit-for-bit across the resume.
        resumeMoveState: cp.moveState,
        // Resume the owned slots (FULL for non-tree terms ⇒ no re-seed ⇒ no RNG consumed); empty at
        // genesis lets the first epoch seed term slots from the chain RNG (matching a continuous run).
        resumeExtra: cp.extra.size > 0 ? cp.extra : baseConfig.resumeExtra,
        // Each epoch is a clean fixed-N advance: no burn-in slice, no iteration-indexed move-weight
        // adaptation (both would make the trajectory iteration-index-dependent, breaking N+N==2N).
        burnIn: 0,
        adaptMoveWeights: false,
        // Reproducibility (reproducibility-leak-audit.md #1): a ledger epoch is EXACTLY N iterations,
        // independent of ambient machine speed or early-stop heuristics.  The default wall-clock cap would
        // truncate a slow volunteer's epoch before N, and an ESS / shouldStop heuristic would stop on a
        // trajectory-dependent condition — either makes the final block a function of CPU speed / config
        // OUTSIDE the manifest, so two honest volunteers produce DIFFERENT (discordant) blocks.  The block
        // claims `steps: cp.epochSize`; it must actually run that many.
        maxWallClockSeconds: Infinity,
        shouldStop: undefined,
        targetESS: undefined,
    };

    const result = await runMCMC(cp.state, epochConfig);

    const nextState = result.finalHistory;
    const nextExtra = persistableExtra(result.finalExtra);
    const nextRngState = result.finalRngState;
    const nextStateHash = checkpointStateHash(nextState, alphabet, nextExtra);

    const claim: BlockClaim = {
        chainId: cp.chainId,
        height: cp.height,            // block index = the height BEFORE this epoch (genesis → 0)
        manifestHash: cp.manifestHash,
        prevStateHash,
        seedIn,
        steps: cp.epochSize,
        nextStateHash,
        seedOut: mtStateToHex(nextRngState),
        tier: cp.tier,
    };
    const id = blockId(claim);

    const checkpoint: LedgerCheckpoint = {
        ...cp,
        height: cp.height + 1,
        state: nextState,
        extra: nextExtra,
        rngState: nextRngState,
        moveState: result.finalMoveState,   // the epoch's collected move adaptation/cursor state
        blocks: [...cp.blocks, claim],
        blockHash: [...cp.blockHash, id],
        blockState: [...cp.blockState, nextState],
    };
    return { checkpoint, result };
}

/**
 * Verify the internal consistency of a checkpoint's epoch chain (NOT re-running the MCMC — that is the
 * auditor's separate job):
 *   - each `blockHash[i]` is the `blockId` of `blocks[i]`;
 *   - consecutive blocks `linksTo` (contiguous height + matching prev/next state hash);
 *   - each block's `nextStateHash` equals `H(blockState[i])` under the given boundary `extra` (empty
 *     for base TKF92 — then `blockState` alone re-derives every committed hash);
 *   - each block's `prevStateHash` equals the prior boundary's committed `nextStateHash` (genesis
 *     anchor `genesisStateHash` supplied for block 0).
 *
 * Returns `{ ok, errors }`.  `boundaryExtra[i]` supplies the epoch-i boundary extra for the
 * `H(blockState[i])` check; omit for empty-extra chains.
 */
export function verifyCheckpointChain(
    cp: LedgerCheckpoint,
    alphabet: Alphabet,
    opts?: { genesisStateHash?: string; boundaryExtra?: Map<string, StateSlot>[] },
): { ok: boolean; errors: string[] } {
    const errors: string[] = [];
    const n = cp.blocks.length;
    if (cp.blockHash.length !== n) errors.push(`blockHash length ${cp.blockHash.length} != blocks ${n}`);
    if (cp.blockState.length !== n) errors.push(`blockState length ${cp.blockState.length} != blocks ${n}`);
    if (cp.height !== n) errors.push(`height ${cp.height} != blocks ${n}`);

    for (let i = 0; i < n; i++) {
        const b = cp.blocks[i];
        if (cp.blockHash[i] !== blockId(b)) errors.push(`block ${i}: blockHash != blockId(claim)`);
        // committed nextStateHash must equal H(blockState[i]).
        const boundaryExtra = opts?.boundaryExtra?.[i];
        const h = checkpointStateHash(cp.blockState[i], alphabet, boundaryExtra);
        if (h !== b.nextStateHash) errors.push(`block ${i}: H(blockState) != committed nextStateHash`);
        // prevStateHash linkage.
        if (i === 0) {
            if (opts?.genesisStateHash !== undefined && b.prevStateHash !== opts.genesisStateHash)
                errors.push('block 0: prevStateHash != genesisStateHash');
        } else {
            if (!linksTo(cp.blocks[i - 1], b)) errors.push(`block ${i}: does not linksTo(block ${i - 1})`);
        }
    }
    return { ok: errors.length === 0, errors };
}

// ---------------------------------------------------------------------------------------------------
// Wire form — the checkpoint IS the manifest's resumable tail, so it must round-trip through JSON.
// History → cigartree (the same codec the fs snapshot + state-digest use); extra → slot codecs; RNG
// state → the compact MT hex.  Everything else is JSON-native.
// ---------------------------------------------------------------------------------------------------

/** The JSON-safe serialized form of a {@link LedgerCheckpoint}. */
export interface SerializedCheckpoint {
    version: 1;
    chainId: string;
    manifestHash: string;
    epochSize: number;
    tier: LedgerTier;
    height: number;
    state: Record<string, unknown>;                                   // cigartree
    extra: Record<string, { kind: string; value: unknown }>;         // serializeExtra
    rngState: string;                                                 // mtStateToHex
    moveState: Record<string, unknown>;                              // JSON-native (per-move serializeState blobs)
    blocks: BlockClaim[];                                             // JSON-native
    blockHash: string[];
    blockState: Record<string, unknown>[];                           // cigartree[]
    alphabet: string[];                                              // for the History decode on load
}

/** Serialize a checkpoint to a JSON-safe object (round-trips through the storage wire). */
export function serializeCheckpoint(cp: LedgerCheckpoint, alphabet: Alphabet): SerializedCheckpoint {
    return {
        version: 1,
        chainId: cp.chainId,
        manifestHash: cp.manifestHash,
        epochSize: cp.epochSize,
        tier: cp.tier,
        height: cp.height,
        state: historyToCigarTree(cp.state, undefined, alphabet),
        extra: serializeExtra(cp.extra),
        rngState: mtStateToHex(cp.rngState),
        moveState: cp.moveState,                                      // already JSON-safe (plain per-move blobs)
        blocks: cp.blocks,
        blockHash: cp.blockHash,
        blockState: cp.blockState.map((h) => historyToCigarTree(h, undefined, alphabet)),
        alphabet: [...alphabet],
    };
}

/** Deserialize a checkpoint from its JSON-safe form.  `alphabet` defaults to the serialized one. */
export function deserializeCheckpoint(snap: SerializedCheckpoint, alphabet?: Alphabet): LedgerCheckpoint {
    const alph = (alphabet ?? snap.alphabet) as Alphabet;
    if (!alph) throw new Error('deserializeCheckpoint: alphabet not provided and not present in snapshot');
    return {
        chainId: snap.chainId,
        manifestHash: snap.manifestHash,
        epochSize: snap.epochSize,
        tier: snap.tier,
        height: snap.height,
        state: cigarTreeToHistory(snap.state, alph),
        extra: deserializeExtra(snap.extra),
        rngState: mtStateFromHex(snap.rngState),
        moveState: snap.moveState ?? {},                             // ?? {} tolerates pre-moveState snapshots
        blocks: snap.blocks,
        blockHash: snap.blockHash,
        blockState: snap.blockState.map((t) => cigarTreeToHistory(t, alph)),
    };
}

/** Convenience: serialize a checkpoint straight to a JSON string (the storage wire). */
export function checkpointToJSON(cp: LedgerCheckpoint, alphabet: Alphabet): string {
    return JSON.stringify(serializeCheckpoint(cp, alphabet));
}

/** Convenience: parse a checkpoint from its JSON string wire form. */
export function checkpointFromJSON(json: string, alphabet?: Alphabet): LedgerCheckpoint {
    return deserializeCheckpoint(JSON.parse(json) as SerializedCheckpoint, alphabet);
}
