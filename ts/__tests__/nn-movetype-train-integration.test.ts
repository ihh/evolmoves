/**
 * M-A3 end-to-end pipeline: a real logged chain → windowed-MSD reward join → one on-policy REINFORCE step →
 * deploy the trained head → it runs.  Validates the whole axis-A training plumbing (featurizer → logger →
 * reward → trainer → class head) composes; the ACTUAL "does it improve ESS/second" question is the research
 * measurement (CPU-isolated, deferred).
 *
 * On-policy alignment: `burnIn:0, thinning:1` ⇒ the logged rows (one per iter) align 1:1 with the recorded
 * samples, so `rowReward[i] = computeWindowedMSD(samples).reward[i]`.
 */
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { parseTreeAndMSA, History } from '../history';
import { runMCMC } from '../mcmc-runner';
import { exponentialBranchLengthPrior } from '../priors';
import type { MoveClass } from '../moves/move-descriptor';
import { computeWindowedMSD } from '../nn/shared/reward';
import { ClassTrainingExample, trainClassHeadReinforce, deployClassHead } from '../nn/movetype/train';
import { makeLinearClassHead } from '../nn/movetype/class-head';
import type { MoveTypePolicy } from '../nn/movetype/policy';

function dnaParams(): TKF92Params {
    const alphabet: Alphabet = ['A', 'C', 'G', 'T'];
    const Q = new DenseRateMatrix(createDummyAlphabetMapping(alphabet));
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, 0.25);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda: 0.05, mu: 0.06, r: 0.4 } };
}

/** Run a logged chain; return the training examples (features+class+baseLogits+reward) + the sample count. */
async function logAndBuildExamples(h0: History, policy: MoveTypePolicy, iters: number): Promise<ClassTrainingExample[]> {
    const infos: { features: Float32Array; chosenClass: MoveClass | null; baseLogits: Map<MoveClass, number> }[] = [];
    const result = await runMCMC(h0, {
        seed: 13579,
        numIterations: iters,
        params: dnaParams(),
        moveWeights: { alignSubtree: 1.0, nni: 0.6, pruneGraftAlign: 0.4, pruneGraft: 0, branchSlide: 0.5 },
        moveTypePolicy: policy,
        subtreeExpansionProb: 0.6,
        bandWidth: Infinity,
        priorTerms: [exponentialBranchLengthPrior(1)],
        recordSampledHistories: true,
        burnIn: 0,
        thinning: 1,
        onMoveTypeSelection: (info) => {
            infos.push({ features: info.features, chosenClass: info.chosenClass ?? null, baseLogits: new Map(info.classLogProbs) as Map<MoveClass, number> });
        },
    });
    const samples = result.trace.sampledHistories;
    const rewards = computeWindowedMSD(samples).reward;
    const examples: ClassTrainingExample[] = [];
    for (let i = 0; i < infos.length && i < rewards.length; i++) {
        if (infos[i].chosenClass === null) continue;
        examples.push({ features: infos[i].features, chosenClass: infos[i].chosenClass!, baseLogits: infos[i].baseLogits, reward: rewards[i] });
    }
    return examples;
}

describe('nn/movetype — end-to-end train pipeline (M-A3)', () => {
    it('log → reward → REINFORCE step → deploy the trained head; the pipeline composes and runs', async () => {
        const alphabet: Alphabet = ['A', 'C', 'G', 'T'];
        const rows = new Map([
            ['A', 'ACGT'], ['B', 'ACCT'], ['C', 'AGGT'], ['D', 'ACGA'],
            ['P', '****'], ['Q', '****'], ['R', '****'],
        ]);
        const h0 = parseTreeAndMSA('((A:0.3,B:0.4)P:0.2,(C:0.35,D:0.45)Q:0.25)R;', rows, alphabet).history;

        // Step 0 (baseline / w=0): log + reward-join + one on-policy step.
        const base = makeLinearClassHead(new Map());   // g_θ≡0
        const examples = await logAndBuildExamples(h0, base, 800);
        expect(examples.length).toBeGreaterThan(300);
        expect(examples.every(e => Number.isFinite(e.reward))).toBe(true);
        // Multiple classes actually chosen (the head has something to allocate over).
        expect(new Set(examples.map(e => e.chosenClass)).size).toBeGreaterThanOrEqual(2);

        const { weights, surrogate } = trainClassHeadReinforce(examples, { lr: 0.1, epochs: 1 });
        expect(Number.isFinite(surrogate[0])).toBe(true);
        expect(weights.size).toBeGreaterThanOrEqual(2);
        // The step moved SOME weight off zero (a nonzero reward variance ⇒ a real gradient).
        let anyNonzero = false;
        for (const w of weights.values()) for (const x of w) if (x !== 0) anyNonzero = true;
        expect(anyNonzero).toBe(true);

        // Deploy the trained head and run a few iters — it produces a valid, finite chain.
        const trained = deployClassHead(weights);
        const examples2 = await logAndBuildExamples(h0, trained, 200);
        expect(examples2.length).toBeGreaterThan(50);
        expect(examples2.every(e => Number.isFinite(e.reward))).toBe(true);
    }, 120000);
});
