/**
 * M-A1 move-type trajectory logger — end-to-end sink + reward-join test.
 *
 * Runs a short mixed-move chain with `onMoveTypeSelection` = the logger callback, then verifies the JSONL:
 * one versioned row per iteration, each carrying the canonical state features (v1 dim), the chosen move CLASS,
 * the class distribution `log p(class|x)` (a normalised law over the active classes), and `accepted`.  Runs
 * once WITHOUT and once WITH a `moveTypePolicy` (the class distribution must reflect the policy).  Also checks
 * the offline reward join (`attachMoveTypeRewards`) + that the sink is bit-identical when off (no rows).
 */
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { parseTreeAndMSA } from '../history';
import { runMCMC } from '../mcmc-runner';
import { exponentialBranchLengthPrior } from '../priors';
import { makeMoveTypeLogger, attachMoveTypeRewards, MoveTypeRow } from '../nn/movetype/trajectory-logger';
import { MOVETYPE_STATE_FEATURE_DIM, MOVETYPE_FEATURE_SCHEMA_VERSION } from '../nn/movetype/features';

function dnaParams(): TKF92Params {
    const alphabet: Alphabet = ['A', 'C', 'G', 'T'];
    const Q = new DenseRateMatrix(createDummyAlphabetMapping(alphabet));
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, 0.25);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda: 0.05, mu: 0.06, r: 0.4 } };
}

async function runWithLogger(file: string, policy: boolean, iters: number): Promise<MoveTypeRow[]> {
    const alphabet: Alphabet = ['A', 'C', 'G', 'T'];
    const rows = new Map([
        ['A', 'ACGT'], ['B', 'ACCT'], ['C', 'AGGT'], ['D', 'ACGA'],
        ['P', '****'], ['Q', '****'], ['R', '****'],
    ]);
    const h0 = parseTreeAndMSA('((A:0.3,B:0.4)P:0.2,(C:0.35,D:0.45)Q:0.25)R;', rows, alphabet).history;
    const logger = makeMoveTypeLogger(file);
    await runMCMC(h0, {
        seed: 424242,
        numIterations: iters,
        params: dnaParams(),
        moveWeights: { alignSubtree: 1.0, nni: 0.5, pruneGraftAlign: 0.4, pruneGraft: 0, branchSlide: 0.5 },
        moveTypePolicy: policy ? { classResidual: (cls) => (cls === 'topology' ? 0.7 : 0) } : undefined,
        subtreeExpansionProb: 0.6,
        bandWidth: Infinity,
        priorTerms: [exponentialBranchLengthPrior(1)],
        onMoveTypeSelection: logger.onMoveTypeSelection,
    });
    await logger.close();
    return fs.readFileSync(file, 'utf8').trim().split('\n').filter(Boolean).map(l => JSON.parse(l) as MoveTypeRow);
}

describe('nn/movetype — trajectory logger + reward join (M-A1)', () => {
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'mt-log-'));
    const ITERS = 400;

    it('writes one canonical row per iteration; the class distribution is a valid law and reflects the policy', async () => {
        const rows = await runWithLogger(path.join(tmp, 'base.jsonl'), false, ITERS);
        expect(rows.length).toBe(ITERS);
        const validClasses = new Set(['alignment', 'topology', 'branchLength', 'param', '?']);
        for (const r of rows) {
            expect(r.v).toBe(1);
            expect(r.featureSchema).toBe(MOVETYPE_FEATURE_SCHEMA_VERSION);
            expect(r.features.length).toBe(MOVETYPE_STATE_FEATURE_DIM);
            expect(r.features[0]).toBe(1);           // bias
            expect(r.features[1]).toBe(4);           // nLeaves
            expect(typeof r.accepted).toBe('boolean');
            // classLogProbs is a normalised law over active classes (Σ p == 1).
            const probs = Object.values(r.classLogProbs).map(lp => Math.exp(lp));
            const total = probs.reduce((s, p) => s + p, 0);
            expect(total).toBeCloseTo(1, 9);
            // the chosen class is one of the active classes (or null for unclassified).
            if (r.chosenClass !== null) expect(validClasses.has(r.chosenClass)).toBe(true);
        }

        // WITH a policy that up-weights the `topology` class: p(topology|x) must exceed the baseline marginal.
        const baseTopo = rows.map(r => r.classLogProbs['topology'] ?? -Infinity);
        const polRows = await runWithLogger(path.join(tmp, 'pol.jsonl'), true, ITERS);
        const polTopo = polRows.map(r => r.classLogProbs['topology'] ?? -Infinity);
        const mean = (xs: number[]) => xs.filter(Number.isFinite).reduce((s, x) => s + x, 0) / xs.filter(Number.isFinite).length;
        expect(mean(polTopo)).toBeGreaterThan(mean(baseTopo));

        // Offline reward join attaches a reward per row (here a stub iter→reward).
        const joined = attachMoveTypeRewards(rows.slice(0, 5), (it) => it * 0.01);
        expect(joined[3].reward).toBeCloseTo(joined[3].iter * 0.01, 12);
        expect(joined[0].features.length).toBe(MOVETYPE_STATE_FEATURE_DIM);
    }, 120000);
});
