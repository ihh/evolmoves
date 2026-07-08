/**
 * The LOAD-BEARING ledger-epoch test: EXACT-RESUME EQUIVALENCE.
 *
 * Running 2 epochs of N — WITH a full checkpoint serialize→deserialize→resume between them — must
 * produce a final History + RNG seedOut BIT-IDENTICAL to running 2N iterations continuously from the
 * same seed.  This is what makes the block chain verifiable: if the resume were not bit-exact, an
 * auditor re-running an epoch's N steps from `seedIn` could not reproduce its committed
 * `nextStateHash`/`seedOut`, and the signed chain would be worthless.
 *
 * Also checks the chain-linkage invariants (`linksTo`, `blockHash[i] == blockId(blocks[i])`) and the
 * self-verification property `H(blockState[i]) == blockHash[i]`'s committed state hash.  The
 * checkpoint is round-tripped through its hex/JSON wire form (not just in-memory) to catch codec bugs.
 */
import { parseTreeAndMSA } from '../history';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { TKF92Params } from '../tkf';
import { runMCMC, type MCMCConfig } from '../mcmc-runner';
import { mtStateToHex } from '../rng';
import { hashChainState } from '../ledger/state-digest';
import { blockId, linksTo } from '../ledger/block';
import { chainStateFromHistory } from '../priors';
import {
    genesisCheckpoint, runEpoch, checkpointToJSON, checkpointFromJSON,
    serializeCheckpoint, deserializeCheckpoint, verifyCheckpointChain, checkpointStateHash,
} from '../ledger/epoch';

const dnaAlphabet: Alphabet = ['A', 'C', 'G', 'T'];

function dnaTKFParams(): TKF92Params {
    const mapping = createDummyAlphabetMapping(dnaAlphabet);
    const matrix = new DenseRateMatrix(mapping);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) matrix.setRate(i, j, 0.1);
    matrix.setNegativeDiagonal();
    return { sub: matrix, indel: { lambda: 0.03, mu: 0.033, r: 0.4 } };
}

function makeHistory() {
    return parseTreeAndMSA(
        '((a:1,b:1)e:1,(c:1,d:1)f:1)g;',
        new Map([
            ['a', 'ACG-'], ['b', 'AC-T'], ['c', '-ACG'], ['d', '-ACT'],
            ['e', '****'], ['f', '****'], ['g', '****'],
        ]),
        dnaAlphabet,
    ).history;
}

/** A base config that exercises alignment, branch-length AND topology moves — burn-in OFF and NO
 *  move-weight adaptation, so the chain is a clean fixed-N advance (N + N == 2N bit-for-bit). */
function baseConfig(seed: number): MCMCConfig {
    return {
        seed,
        numIterations: 0,          // overridden per epoch / for the continuous run
        params: dnaTKFParams(),
        moveWeights: {
            alignSubtree: 1,
            pruneGraftAlign: 1,
            pruneGraft: 1,
            treeScale: 1,
            branchSlide: 1,
        },
        subtreeExpansionProb: 0.5,
        bandWidth: Infinity,
        thinning: 1,
        burnIn: 0,
        logScaleBound: 0.1,
        alphabet: dnaAlphabet,
    };
}

const MANIFEST = { model: 'dna-test', data: 'inline-stockholm', version: 1 };

test('EXACT-RESUME: two epochs of N (serialize→deserialize→resume) == one continuous 2N run, bit-for-bit', async () => {
    const N = 12;
    const seed = 1234;

    // --- continuous 2N reference run ---
    const cont = await runMCMC(makeHistory(), { ...baseConfig(seed), numIterations: 2 * N });
    const contStateHash = hashChainState(chainStateFromHistory(cont.finalHistory), dnaAlphabet);
    const contSeedOutHex = mtStateToHex(cont.finalRngState);

    // --- epoch chain: genesis → epoch 1 → (serialize/deserialize) → epoch 2 ---
    const genesis = genesisCheckpoint({
        manifest: MANIFEST, epochSize: N, seed, tier: 'wasm-f64', initialHistory: makeHistory(),
    });
    const cp1 = (await runEpoch(genesis, baseConfig(seed), dnaAlphabet)).checkpoint;

    // Round-trip the checkpoint through the JSON/hex WIRE FORM between epochs (catches codec bugs).
    const wire = checkpointToJSON(cp1, dnaAlphabet);
    expect(typeof wire).toBe('string');
    const cp1resumed = checkpointFromJSON(wire);

    // The deserialized checkpoint's resumable position must be intact.
    expect(mtStateToHex(cp1resumed.rngState)).toBe(mtStateToHex(cp1.rngState));
    expect(hashChainState(chainStateFromHistory(cp1resumed.state), dnaAlphabet))
        .toBe(hashChainState(chainStateFromHistory(cp1.state), dnaAlphabet));

    const cp2 = (await runEpoch(cp1resumed, baseConfig(seed), dnaAlphabet)).checkpoint;

    // === THE LOAD-BEARING ASSERTIONS: epoch(N)∘epoch(N) == continuous(2N) bit-for-bit ===
    expect(mtStateToHex(cp2.rngState)).toBe(contSeedOutHex);                                 // exact seedOut
    expect(hashChainState(chainStateFromHistory(cp2.state), dnaAlphabet)).toBe(contStateHash); // exact final state
});

test('CHAIN LINKAGE: blockHash is a hash chain (linksTo) with blockHash[i] == blockId(blocks[i])', async () => {
    const N = 10, seed = 77;
    let cp = genesisCheckpoint({ manifest: MANIFEST, epochSize: N, seed, initialHistory: makeHistory() });
    const genesisStateHash = checkpointStateHash(cp.state, dnaAlphabet, cp.extra);

    cp = (await runEpoch(cp, baseConfig(seed), dnaAlphabet)).checkpoint;   // epoch 0 (height 0 → 1)
    cp = (await runEpoch(cp, baseConfig(seed), dnaAlphabet)).checkpoint;   // epoch 1 (height 1 → 2)
    cp = (await runEpoch(cp, baseConfig(seed), dnaAlphabet)).checkpoint;   // epoch 2 (height 2 → 3)

    expect(cp.height).toBe(3);
    expect(cp.blocks.length).toBe(3);
    expect(cp.blockHash.length).toBe(3);
    expect(cp.blockState.length).toBe(3);
    expect(cp.epochSize).toBe(N);           // epoch size is immutable across "run N more"
    for (const b of cp.blocks) expect(b.steps).toBe(N);

    // blockHash[i] is the content id of blocks[i].
    for (let i = 0; i < 3; i++) expect(cp.blockHash[i]).toBe(blockId(cp.blocks[i]));

    // consecutive blocks form a valid parent→child link.
    expect(linksTo(cp.blocks[0], cp.blocks[1])).toBe(true);
    expect(linksTo(cp.blocks[1], cp.blocks[2])).toBe(true);
    expect(cp.blocks[0].nextStateHash).toBe(cp.blocks[1].prevStateHash);
    expect(cp.blocks[1].nextStateHash).toBe(cp.blocks[2].prevStateHash);

    // genesis anchor: block 0's prevStateHash == H(genesis state).
    expect(cp.blocks[0].prevStateHash).toBe(genesisStateHash);
    // each block's seedIn == prior block's seedOut (RNG hash chain).
    expect(cp.blocks[1].seedIn).toBe(cp.blocks[0].seedOut);
    expect(cp.blocks[2].seedIn).toBe(cp.blocks[1].seedOut);

    // full internal-consistency verifier (empty extra ⇒ blockState alone re-derives every hash).
    expect(verifyCheckpointChain(cp, dnaAlphabet, { genesisStateHash })).toEqual({ ok: true, errors: [] });
});

test('SELF-VERIFYING TRACE: H(blockState[i]) equals the state hash committed in blockHash[i]', async () => {
    const N = 8, seed = 2026;
    let cp = genesisCheckpoint({ manifest: MANIFEST, epochSize: N, seed, initialHistory: makeHistory() });
    cp = (await runEpoch(cp, baseConfig(seed), dnaAlphabet)).checkpoint;
    cp = (await runEpoch(cp, baseConfig(seed), dnaAlphabet)).checkpoint;

    for (let i = 0; i < cp.blocks.length; i++) {
        // blockState[i] is the actual History at epoch boundary i (the thinned trace, thinning = N).
        const h = checkpointStateHash(cp.blockState[i], dnaAlphabet);   // empty-extra chain
        expect(h).toBe(cp.blocks[i].nextStateHash);                     // == the committed state hash
    }
});

test('partial epoch: a wall-clock-style early stop + resume yields a block bit-identical to one full epoch', async () => {
    const N = 10, seed = 3;
    // Reference: one uninterrupted N-iteration epoch.
    const genA = genesisCheckpoint({ manifest: MANIFEST, epochSize: N, seed, initialHistory: makeHistory() });
    const full = (await runEpoch(genA, baseConfig(seed), dnaAlphabet)).checkpoint;
    expect(full.height).toBe(1);
    expect(full.blockHash.length).toBe(1);

    // Chunked: force the first chunk to stop early (the wall-clock analogue), then resume for the remainder.
    const genB = genesisCheckpoint({ manifest: MANIFEST, epochSize: N, seed, initialHistory: makeHistory() });
    let calls = 0;
    const chunk1cfg: MCMCConfig = { ...baseConfig(seed), shouldStop: () => (++calls > 7) };   // stop after ~7 iters
    const partial = (await runEpoch(genB, chunk1cfg, dnaAlphabet)).checkpoint;
    expect(partial.height).toBe(0);                                   // NOT postable — no block yet
    expect(partial.blockHash.length).toBe(0);
    expect(partial.epochIter).toBeGreaterThan(0);
    expect(partial.epochIter).toBeLessThan(N);
    expect(partial.epochStart).toBeDefined();

    const done = (await runEpoch(partial, baseConfig(seed), dnaAlphabet)).checkpoint;           // resume the rest
    expect(done.height).toBe(1);
    expect(done.epochIter).toBe(0);

    // The block spans the whole [start, start+N] and is bit-identical to the single-shot run.
    expect(done.blockHash).toEqual(full.blockHash);
    expect(done.blocks[0].steps).toBe(N);
    expect(done.blocks[0].nextStateHash).toBe(full.blocks[0].nextStateHash);
    expect(done.blocks[0].seedOut).toBe(full.blocks[0].seedOut);
    expect(mtStateToHex(done.rngState)).toBe(mtStateToHex(full.rngState));
});

test('moveState: flows genesis → epoch → wire (the kernel-side auxiliary-state seam)', async () => {
    const N = 4, seed = 5;
    const genesis = genesisCheckpoint({ manifest: MANIFEST, epochSize: N, seed, initialHistory: makeHistory() });
    expect(genesis.moveState).toEqual({});                            // no adaptation at genesis
    const cp1 = (await runEpoch(genesis, baseConfig(seed), dnaAlphabet)).checkpoint;
    expect(cp1.moveState).toBeDefined();                             // runEpoch collected it from runMCMC's finalMoveState
    // The checkpoint carries ARBITRARY per-move state (step sizes, round-robin cursors, running stats) across
    // the wire — inject the kinds the real moves emit and confirm it survives serialize→JSON→deserialize.
    const injected = { ...cp1, moveState: { 'sub.omegaSlide': { logSigma: -0.73 }, 'dynfield.piArchBlockGibbs': { nextArch: 3, K: 2, S: [1, 2] } } };
    const back = deserializeCheckpoint(JSON.parse(JSON.stringify(serializeCheckpoint(injected, dnaAlphabet))));
    expect(back.moveState).toEqual(injected.moveState);
});

test('WIRE FORM: serialize→deserialize is a faithful round-trip (state, rng, blocks, trace)', async () => {
    const N = 6, seed = 9;
    let cp = genesisCheckpoint({ manifest: MANIFEST, epochSize: N, seed, initialHistory: makeHistory() });
    cp = (await runEpoch(cp, baseConfig(seed), dnaAlphabet)).checkpoint;
    cp = (await runEpoch(cp, baseConfig(seed), dnaAlphabet)).checkpoint;

    const snap = serializeCheckpoint(cp, dnaAlphabet);
    // Structured-clone / JSON safety.
    const cp2 = deserializeCheckpoint(JSON.parse(JSON.stringify(snap)));

    expect(cp2.chainId).toBe(cp.chainId);
    expect(cp2.manifestHash).toBe(cp.manifestHash);
    expect(cp2.epochSize).toBe(cp.epochSize);
    expect(cp2.tier).toBe(cp.tier);
    expect(cp2.height).toBe(cp.height);
    expect(cp2.blockHash).toEqual(cp.blockHash);
    expect(cp2.blocks).toEqual(cp.blocks);
    expect(mtStateToHex(cp2.rngState)).toBe(mtStateToHex(cp.rngState));
    // History arrays round-trip to the identical committed hashes.
    expect(hashChainState(chainStateFromHistory(cp2.state), dnaAlphabet))
        .toBe(hashChainState(chainStateFromHistory(cp.state), dnaAlphabet));
    for (let i = 0; i < cp.blockState.length; i++)
        expect(checkpointStateHash(cp2.blockState[i], dnaAlphabet)).toBe(cp.blocks[i].nextStateHash);

    // The verifier still passes on the round-tripped checkpoint.
    expect(verifyCheckpointChain(cp2, dnaAlphabet).ok).toBe(true);
});
