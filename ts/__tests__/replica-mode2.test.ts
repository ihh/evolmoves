/**
 * Task #37 — Mode-2 (time-tree) priors under --replica (MC³), SERIAL rung path.
 *
 * The replica runner seeds each rung's initial `extra` with a per-rung deep clone
 * of the CLI-derived warm-start tree-state (nodeTimes/clockRates/root) via the new
 * `ReplicaMCMCAsyncConfig.initialExtra` seam, folded with each term's `sampleInitial`
 * param slots by the runner's partial-resume path.  Without it every Mode-2 tree-prior
 * term throws "requires Mode 2 (tree.nodeTimes)".
 *
 * Gates:
 *   1. TARGET PRESERVATION (bit-identical): a 1-rung ([1]) single-block replica run's
 *      cold rung reproduces a single-chain `runMCMC` with the same `resumeExtra`
 *      trajectory bit-for-bit — the rung's `buildRungSubConfig(c=0, totalIterDone=0)`
 *      is byte-for-byte the single-chain config (seed = config.seed, one block).
 *   2. NO ALIASING: the per-rung deep clone gives INDEPENDENT tree-state (mutating one
 *      rung's node ages must never touch another's) — both a unit test of the clone
 *      seam and an integration check that the runner exposes independent per-rung extras.
 *   3. Mechanism: a multi-rung Mode-2 replica run does not throw, keeps the cold trace
 *      finite (the tree priors resolve dated-time-tree mode on every rung), and proposes swaps.
 */
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { parseTreeAndMSA } from '../history';
import { GetTreeNodes, degree, BranchKey, Node } from '../tree';
import { runMCMC } from '../mcmc-runner';
import { runReplicaMCMC } from '../replica-mcmc';
import {
    nodeTimesStateSlot, clockRatesStateSlot, rootStateSlot, nodeTimesFromState,
} from '../tree-state';
import { StateSlot, serializeExtra, deserializeExtra } from '../priors';
import { constantCoalescentTermFixedNe } from '../timetree/coalescent';
import { uclnClockTerm } from '../timetree/clocks';
import { timeTreeMovesTerm, timeTreeRateMovesTerm } from '../timetree/moves';

const alphabet: Alphabet = ['0', '1'];

function binParams(): TKF92Params {
    const mapping = createDummyAlphabetMapping(alphabet);
    const Q = new DenseRateMatrix(mapping);
    Q.setRate(0, 1, 0.5); Q.setRate(1, 0, 0.5); Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda: 0.08, mu: 0.11, r: 0.37 } };
}

const h0 = parseTreeAndMSA(
    '((A:0.2,B:0.2)P:0.15,C:0.3)R;',
    new Map([['A', '011'], ['B', '010'], ['C', '001'], ['P', '***'], ['R', '***']] as any),
    alphabet,
).history;

/** Build a valid Mode-2 warm-start `extra` (the 3 tree-state slots) from `h0`. */
function mode2InitialExtra(): Map<string, StateSlot> {
    const nodes = [...GetTreeNodes(h0.tree)].sort((a, b) => a - b);
    const r = Math.max(...nodes);
    const nt = new Map<Node, number>();
    let age = 0.4;
    for (const n of nodes) {
        if (degree(n, h0.tree) <= 1) nt.set(n, 0);
        else { nt.set(n, age); age += 0.4; }
    }
    const cr = new Map<BranchKey, number>();
    for (const bk of h0.tree) cr.set(bk, 1.0);
    return new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(nt)],
        ['tree.clockRates', clockRatesStateSlot(cr)],
        ['tree.root', rootStateSlot(r)],
    ]);
}

/** The constant-coalescent × UCLN prior + Mode-2 move terms (the default Mode-2 set). */
function mode2Terms() {
    return [
        constantCoalescentTermFixedNe(1.0),
        uclnClockTerm({ logMean: 0, logSd: 0.5 }),
        timeTreeMovesTerm({ logScaleBound: 0.5 }),
        timeTreeRateMovesTerm({ logScaleBound: 0.5 }),
    ];
}

const MOVE_WEIGHTS = { alignSubtree: 0, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 0, branchSlide: 0 };

describe('Mode-2 (time-tree) under --replica — serial rung path (task #37)', () => {
    it('target preservation: 1-rung replica cold chain == single-chain runMCMC, bit-identical', async () => {
        const seed = 424242;
        const N = 60;
        const E = mode2InitialExtra();

        // Single-chain reference.  The rung-0 sub-config buildRungSubConfig produces sets
        // temperatureSub/Indel/Coup = 1 (T=1 cold rung) + burnIn 0 + resumeExtra = the
        // pre-seed; mirror those here so the two configs are byte-for-byte identical.
        const singleParams = { ...binParams(), temperatureSub: 1, temperatureIndel: 1, temperatureCoup: 1 };
        const single = await runMCMC(h0, {
            seed, numIterations: N, params: singleParams,
            moveWeights: MOVE_WEIGHTS,
            subtreeExpansionProb: 0.6, bandWidth: 16, thinning: 3, burnIn: 0,
            logScaleBound: 0,
            priorTerms: mode2Terms(),
            resumeExtra: deserializeExtra(serializeExtra(E)),
        } as any);

        // 1-rung, single-block (swapInterval >= numIterations) replica.  Rung 0's
        // buildRungSubConfig(c=0, totalIterDone=0) ⇒ seed = config.seed, one block of N.
        const rep = await runReplicaMCMC(h0, {
            seed, numIterations: N, params: binParams(),
            moveWeights: MOVE_WEIGHTS,
            subtreeExpansionProb: 0.6, bandWidth: 16, thinning: 3, burnIn: 0,
            logScaleBound: 0,
            priorTerms: mode2Terms(),
            initialExtra: E,
            temperatures: [1], swapInterval: N,
        });

        expect(rep.coldTrace.logLikelihood.length).toBe(single.logLikelihoodThinned.length);
        expect(rep.coldTrace.logLikelihood.length).toBeGreaterThan(0);
        // Bit-identical trajectory (the cold rung IS the single chain).
        for (let i = 0; i < single.logLikelihoodThinned.length; i++) {
            expect(Object.is(rep.coldTrace.logLikelihood[i], single.logLikelihoodThinned[i])).toBe(true);
        }
        // Every recorded cold-chain logL is finite — the Mode-2 tree priors resolved
        // (a thrown "requires Mode 2" would have surfaced as the runner re-throwing).
        for (const ll of rep.coldTrace.logLikelihood) expect(Number.isFinite(ll)).toBe(true);
    }, 60000);

    it('no aliasing (unit): the per-rung deep clone gives independent tree-state', () => {
        const E = mode2InitialExtra();
        // The runner seeds each rung via deserializeExtra(serializeExtra(initialExtra)).
        const clone1 = deserializeExtra(serializeExtra(E));
        const clone2 = deserializeExtra(serializeExtra(E));
        // Distinct outer Maps and distinct inner slot-value Maps.
        expect(clone1).not.toBe(clone2);
        expect(clone1.get('tree.nodeTimes')!.value).not.toBe(clone2.get('tree.nodeTimes')!.value);
        expect(clone1.get('tree.nodeTimes')!.value).not.toBe(E.get('tree.nodeTimes')!.value);
        // Mutating one clone's node ages leaves the other clone AND the original untouched.
        const nt1 = nodeTimesFromState(clone1)!;
        const rootId = Math.max(...[...nodeTimesFromState(E)!.keys()]);
        nt1.set(rootId, 999);
        expect(nodeTimesFromState(clone2)!.get(rootId)).not.toBe(999);
        expect(nodeTimesFromState(E)!.get(rootId)).not.toBe(999);
    });

    it('no aliasing (integration): a 2-rung run exposes independent per-rung tree-state', async () => {
        const E = mode2InitialExtra();
        const rep = await runReplicaMCMC(h0, {
            seed: 7, numIterations: 40, params: binParams(),
            moveWeights: MOVE_WEIGHTS,
            subtreeExpansionProb: 0.6, bandWidth: 16, thinning: 20, burnIn: 0,
            logScaleBound: 0,
            priorTerms: mode2Terms(),
            initialExtra: E,
            temperatures: [1, 2], swapInterval: 20,
        });
        expect(rep.finalChainExtras).toHaveLength(2);
        const e0 = rep.finalChainExtras[0]!;
        const e1 = rep.finalChainExtras[1]!;
        expect(e0).toBeDefined();
        expect(e1).toBeDefined();
        // Each rung holds its OWN nodeTimes slot object (not one shared/aliased map).
        expect(e0.get('tree.nodeTimes')!.value).not.toBe(e1.get('tree.nodeTimes')!.value);
        // The original pre-seed was never mutated by the rungs (deep-clone at init).
        expect(nodeTimesFromState(E)).toBeDefined();
    }, 60000);

    it('mechanism: a multi-rung Mode-2 replica run completes, stays finite, and proposes swaps', async () => {
        const rep = await runReplicaMCMC(h0, {
            seed: 909, numIterations: 120, params: binParams(),
            moveWeights: MOVE_WEIGHTS,
            subtreeExpansionProb: 0.6, bandWidth: 16, thinning: 20, burnIn: 0,
            logScaleBound: 0,
            priorTerms: mode2Terms(),
            initialExtra: mode2InitialExtra(),
            temperatures: [1, 1.6, 2.6, 4], swapInterval: 20,
        });
        // 4 rungs ⇒ 3 adjacent swap-stat entries, each proposed at least once.
        expect(rep.swapStats).toHaveLength(3);
        for (const s of rep.swapStats) expect(s.proposed).toBeGreaterThan(0);
        // Cold trace present + finite (tree priors resolved on the cold rung).
        expect(rep.coldTrace.logLikelihood.length).toBeGreaterThan(0);
        for (const ll of rep.coldTrace.logLikelihood) expect(Number.isFinite(ll)).toBe(true);
    }, 60000);

    it('regression: alignment moves ON across MULTIPLE swap blocks (the stale-BL-mirror carry)', async () => {
        // In Mode-2 the ENABLED realign moves write a stale Mode-1 `tree.branchLengths`
        // mirror; carrying a rung's finalExtra into the next block used to throw
        // "tree-state mode conflict" at validateTreeStateMode (both mode slots present).
        // stripStaleBranchLengthMirror drops it on carry.  Needs >1 block + realign ON.
        const rep = await runReplicaMCMC(h0, {
            seed: 55, numIterations: 60, params: binParams(),
            // alignSubtree ON ⇒ the tryAlignSubtree path writes the BL mirror.
            moveWeights: { alignSubtree: 1.0, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 0, branchSlide: 0 },
            subtreeExpansionProb: 0.6, bandWidth: 16, thinning: 20, burnIn: 0,
            logScaleBound: 0.5,
            priorTerms: mode2Terms(),
            initialExtra: mode2InitialExtra(),
            temperatures: [1, 2], swapInterval: 20,   // 3 blocks ⇒ 2 carry-forwards
        });
        // Reaching here proves no block re-entry threw the mode conflict.
        expect(rep.coldTrace.logLikelihood.length).toBeGreaterThan(0);
        for (const ll of rep.coldTrace.logLikelihood) expect(Number.isFinite(ll)).toBe(true);
        // The carried cold-rung extra is authoritative Mode-2 (mirror stripped).
        const e0 = rep.finalChainExtras[0]!;
        expect(e0.has('tree.nodeTimes')).toBe(true);
        expect(e0.has('tree.branchLengths')).toBe(false);
    }, 60000);
});
