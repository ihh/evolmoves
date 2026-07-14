/**
 * Checkpoint/resume BIT-IDENTICALITY across EVERY move type — the guard for the whole class of
 * "resume-unsafe" bugs found + fixed 2026-07-14.
 *
 * The class: a move whose behaviour depends on something that is NOT a pure function of the
 * chain's current-state CONTENT, and therefore differs when the state is reconstructed from a
 * checkpoint.  Two mechanisms were found and eliminated:
 *
 *   1. SET/MAP ITERATION ORDER.  The topology/alignment moves selected a candidate by
 *      `rng()`-indexing a list built in `history.tree` (a `Set`) insertion order — an artifact of
 *      how the tree was BUILT (move history), not its content.  A checkpoint→cigartree→History
 *      round trip has the SAME branches in a DIFFERENT Set-insertion order, so the same RNG draw
 *      picked a different branch.  Fixed by enumerating in CANONICAL (sorted node/BranchKey) order
 *      everywhere a list feeds an rng-indexed selection (`proposeAttachmentPoint`,
 *      `enumerateAttachmentCandidates`, `enumerateNNIMoves`, `timeValidEdges`, alignNode/alignBranch/
 *      sliceBranch/indel-ordering/multifamily/the dated reattach j,x,kids picks).
 *
 *   2. RUN CONSTANT DERIVED FROM THE INITIAL STATE.  reattachMtm's Exp pendant `rate` defaulted to
 *      `1/mean-INITIAL-branch-length`, baked once at start-of-run; on resume the "initial" history
 *      is the EVOLVED checkpoint, so the rate — and thus the proposal — differed.  Fixed by
 *      replacing it with a logNormal MULTIPLIER of the CURRENT pendant (data-independent σ), which
 *      is restored exactly on resume and is DB-correct per direction.
 *
 * This test runs each move with the DEFAULT config (no explicit tunables — the real-world resume
 * scenario) and asserts a straight run of N iterations is byte-identical (final history cigartree)
 * to N/2 + `resumeMCMC` for N/2, via an in-memory checkpoint store.  If a future move re-introduces
 * either mechanism, exactly this test fails.
 */
import { runMCMC, resumeMCMC, MCMCConfig, MoveType } from '../mcmc-runner';
import { memoryCheckpointStore } from '../checkpoint-store-memory';
import { parseTreeAndMSA, History } from '../history';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { TKF92Params } from '../tkf';
import { historyToCigarTree } from '../cigartree';

const dna: Alphabet = ['A', 'C', 'G', 'T'];
function params(): TKF92Params {
    const m = createDummyAlphabetMapping(dna);
    const Q = new DenseRateMatrix(m);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, 0.1);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda: 0.01, mu: 0.011, r: 0.5 } };
}
function makeH(): History {
    return parseTreeAndMSA(
        '((a:1,b:1)e:1,(c:1,d:1)f:1)g;',
        new Map([['a', 'ACGT'], ['b', 'ACGA'], ['c', 'TCGA'], ['d', 'TCGT'], ['e', '****'], ['f', '****'], ['g', '****']]),
        dna,
    ).history;
}
function cfg(moveWeights: Partial<Record<MoveType, number>>, o: Partial<MCMCConfig> = {}): MCMCConfig {
    return {
        seed: 42, numIterations: 30, params: params(),
        moveWeights: moveWeights as MCMCConfig['moveWeights'],
        subtreeExpansionProb: 0.5, bandWidth: Infinity, thinning: 1, logScaleBound: 0.1,
        alphabet: dna, ...o,
    };
}

async function straightEqualsResume(moveWeights: Partial<Record<MoveType, number>>): Promise<boolean> {
    const N = 30, half = 15;
    const straight = await runMCMC(makeH(), cfg(moveWeights, { numIterations: N }));
    const store = memoryCheckpointStore();
    await runMCMC(makeH(), cfg(moveWeights, { numIterations: half, checkpointStore: store, snapshotPath: 'mem', snapshotInterval: 10000 }));
    const resumed = await resumeMCMC('mem', cfg(moveWeights, { numIterations: N, checkpointStore: store, snapshotPath: 'mem' }));
    const cs = JSON.stringify(historyToCigarTree(straight.finalHistory, undefined, dna));
    const cr = JSON.stringify(historyToCigarTree(resumed.finalHistory, undefined, dna));
    return cs === cr;
}

describe('checkpoint/resume is bit-identical for every move (default config)', () => {
    // One entry per Mode-1 move that touches topology, alignment, or branch lengths — the ones
    // whose selection/proposal must be a pure function of current-state content.
    const MOVES: Array<[string, Partial<Record<MoveType, number>>]> = [
        ['reattachMtm', { reattachMtm: 4 }],
        ['batchReattach', { batchReattach: 4 }],
        ['pruneGraftAlign', { pruneGraftAlign: 4 }],
        ['pruneGraft', { pruneGraft: 4 }],
        ['nni', { nni: 4 }],
        ['nniAlign', { nniAlign: 4 }],
        ['slideNode', { slideNode: 4 }],
        ['slideNodeAlign', { slideNodeAlign: 4 }],
        ['alignSubtree', { alignSubtree: 4 }],
        ['alignBranch', { alignBranch: 4 }],
        ['alignNode', { alignNode: 4 }],
        ['branchSlide', { branchSlide: 4 }],
        ['mixed-all', { reattachMtm: 2, batchReattach: 1, pruneGraftAlign: 1, nni: 1, nniAlign: 1, slideNode: 1, alignSubtree: 1, alignBranch: 1, alignNode: 1, branchSlide: 1 }],
    ];
    for (const [name, mw] of MOVES) {
        it(`${name}: straight N == N/2 + resume N/2 (byte-identical final history)`, async () => {
            expect(await straightEqualsResume(mw)).toBe(true);
        }, 60000);
    }
});
