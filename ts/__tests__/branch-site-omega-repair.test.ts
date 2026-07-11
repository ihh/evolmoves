/**
 * Branch-site ω (F2.12, Yang-Nielsen model A) moving-alignment born-only column repair
 * (`\secref{branchsite-moving-align}`, `ts/substmodels/branch-site-omega-repair.ts`).  Two guards:
 *
 *  1. **Born-seat reverse-density identity** (the DB-critical pin): the repair's Hastings
 *     correction makes the DECOUPLED accept exactly reproduce the true branch-site target ratio.  I.e.
 *       H_repair + priorDelta(branch-site) + (ℓ_base(H') − ℓ_base(H)) == L_bs(H',z') − L_bs(H,z),
 *     for any drawn z' — the algebraic statement that the born-seat categorical `Cat(w)` density
 *     cancels the runner's multinomial allocation prior delta (`\eqref{eq:branchsitemovingaccept}`).
 *     A sign error in the seat ratio or a wrong base subtraction breaks it.  Checked on a born-column
 *     fixture AND a destroyed-column fixture, over several RNG seeds.  UNLIKE CAT, there is NO
 *     G_0-profile-draw cancellation (the 4 generators are fixed by the current ω's).
 *
 *  2. **Fixed-alignment bit-identicality**: supplying `base` (which wires `realignDecoupledFactors`
 *     + `onHistoryProposed`) must not perturb a chain with the alignment moves OFF — a term stripped
 *     of the two fields drives a byte-identical trajectory.
 */
import { parseTreeAndMSA, History } from '../history';
import { codonAlphabet, tokenizeCodonRow } from '../substmodels/codon';
import { buildGY94RateMatrix, N_SENSE_CODONS } from '../substmodels/goldman-yang';
import {
    branchSiteOmegaPrior, buildBranchSiteOmegaConfig,
    readSiteClass,
    BRANCH_SITE_OMEGA_CLASS_SLOT, BRANCH_SITE_OMEGA_WEIGHT_SLOT, BRANCH_SITE_OMEGA_PARAMS_SLOT,
} from '../substmodels/branch-site-omega';
import { branchSiteColumnChangingRepair, __branchSiteRepairInternals__ } from '../substmodels/branch-site-omega-repair';
import { buildClusterContext } from '../cluster/cluster-likelihood';
import { TKF92Params } from '../tkf';
import { ChainState, StateSlot, LogTargetTerm, chainStateFromHistory } from '../priors';
import { runMCMC } from '../mcmc-runner';
import { mersenneTwisterRNG } from '../rng';

const uniform = () => new Array(N_SENSE_CODONS).fill(1 / N_SENSE_CODONS);
const KAPPA = 2;
const O0 = 0.3, O2 = 2.5, DELTA = 1;
const WEIGHTS = [0.4, 0.3, 0.2, 0.1];   // non-uniform ⇒ born/destroyed seat densities differ

function codonBase(): TKF92Params {
    return { sub: buildGY94RateMatrix(1, KAPPA, uniform(), true), indel: { lambda: 0.02, mu: 0.025, r: 0.5 } };
}
function codonHistoryFrom(rows: [string, string][]): History {
    return parseTreeAndMSA('((A:0.4,B:0.5)P:0.3,C:0.6)R;', new Map(rows), codonAlphabet(), '-', undefined, (r) => tokenizeCodonRow(r)).history;
}
/** oldState carrying branch-site classes (per column index), weights, and ω's. */
function oldStateWithClasses(h: History, classOf: (i: number) => number): ChainState {
    const st = chainStateFromHistory(h);
    const ctx = buildClusterContext(h);
    const assign = new Map<string, string>();
    ctx.msa.forEach((col, i) => assign.set(ctx.colHash.get(col)!, String(classOf(i))));
    st.extra.set(BRANCH_SITE_OMEGA_CLASS_SLOT, { kind: 'StringMap', value: assign });
    st.extra.set(BRANCH_SITE_OMEGA_WEIGHT_SLOT, { kind: 'RealArray', value: [...WEIGHTS] });
    st.extra.set(BRANCH_SITE_OMEGA_PARAMS_SLOT, { kind: 'RealArray', value: [O0, O2] });
    return st;
}

describe('branch-site ω moving-alignment born-only column repair', () => {
    const base = codonBase();
    const term = branchSiteOmegaPrior({ codonFreqs: uniform(), kappa: KAPPA, foregroundTaxa: ['A'], mode: 'stem', initialOmegas: [O0, O2], dirichletConc: DELTA, base });
    const cfg = buildBranchSiteOmegaConfig({ codonFreqs: uniform(), kappa: KAPPA, foregroundTaxa: ['A'], mode: 'stem', initialOmegas: [O0, O2], dirichletConc: DELTA });
    const subOverride = term.likelihoodFactorOverrides!.get('substitution-felsenstein')!;

    /** The algebraic DB identity: decoupled accept + repair == true branch-site target ratio. */
    async function assertRepairIdentity(oldState: ChainState, hPrime: History, rng: () => number): Promise<void> {
        const { extraPatch, logHR } = branchSiteColumnChangingRepair(oldState, hPrime, rng, { cfg, base });
        const patched = new Map(oldState.extra);
        for (const [k, v] of extraPatch) patched.set(k, v);

        const lBsNew = await subOverride(hPrime, {} as never, patched);
        const lBsOld = await subOverride(oldState.history, {} as never, oldState.extra);
        const ctxNew = buildClusterContext(hPrime), ctxOld = buildClusterContext(oldState.history);
        const lBaseNew = __branchSiteRepairInternals__.baseSubLogL(hPrime, ctxNew, base);
        const lBaseOld = __branchSiteRepairInternals__.baseSubLogL(oldState.history, ctxOld, base);
        const priorDelta = term.logProb!({ history: hPrime, extra: patched }) - term.logProb!(oldState);

        const lhs = logHR + priorDelta + (lBaseNew - lBaseOld);
        const rhs = lBsNew - lBsOld;
        expect(Number.isFinite(lhs)).toBe(true);
        expect(lhs).toBeCloseTo(rhs, 9);
    }

    test("born-column fixture: H' adds one codon column (persisting + born, no destroyed)", async () => {
        const h = codonHistoryFrom([['A', 'ACGACG'], ['B', 'ACGACG'], ['C', 'ACGACG'], ['P', '******'], ['R', '******']]);
        const hPrime = codonHistoryFrom([['A', 'ACGACGACG'], ['B', 'ACGACGACG'], ['C', 'ACGACGACG'], ['P', '*********'], ['R', '*********']]);
        for (const seed of [11, 22, 33, 44, 55, 66]) {
            await assertRepairIdentity(oldStateWithClasses(h, (i) => (i === 0 ? 2 : 0)), hPrime, mersenneTwisterRNG(seed));
        }
    });

    test("destroyed-column fixture: H' drops a column (its class is un-seated)", async () => {
        const h = codonHistoryFrom([['A', 'ACGACGACG'], ['B', 'ACGACGACG'], ['C', 'ACGACGACG'], ['P', '*********'], ['R', '*********']]);
        const hPrime = codonHistoryFrom([['A', 'ACGACG'], ['B', 'ACGACG'], ['C', 'ACGACG'], ['P', '******'], ['R', '******']]);
        // column 2 of h (assigned to a non-default class) is destroyed ⇒ revSeat fires with w_class.
        for (const seed of [7, 13, 21, 34]) {
            await assertRepairIdentity(oldStateWithClasses(h, (i) => (i === 2 ? 3 : 1)), hPrime, mersenneTwisterRNG(seed));
        }
    });

    test('no-column-change ⇒ zero correction (bit-identical repair)', () => {
        const h = codonHistoryFrom([['A', 'ACGACG'], ['B', 'ACGACG'], ['C', 'ACGACG'], ['P', '******'], ['R', '******']]);
        const oldState = oldStateWithClasses(h, (i) => (i === 0 ? 2 : 1));
        const { logHR } = branchSiteColumnChangingRepair(oldState, h, mersenneTwisterRNG(99), { cfg, base });
        expect(logHR).toBeCloseTo(0, 12);
    });

    test('fixed-alignment: the repair fields are inert when alignment moves are OFF', async () => {
        const h = codonHistoryFrom([['A', 'ACGACG'], ['B', 'ACGACG'], ['C', 'ACGACG'], ['P', '******'], ['R', '******']]);
        const withRepair = branchSiteOmegaPrior({ codonFreqs: uniform(), kappa: KAPPA, foregroundTaxa: ['A'], mode: 'stem', initialOmegas: [O0, O2], dirichletConc: DELTA, base });
        // A structural clone stripped of the two new fields (same operators/logProb/override object refs).
        const noRepair: LogTargetTerm = { ...withRepair };
        delete (noRepair as { realignDecoupledFactors?: unknown }).realignDecoupledFactors;
        delete (noRepair as { onHistoryProposed?: unknown }).onHistoryProposed;

        const cfgRun = {
            seed: 2026, params: base, numIterations: 300,
            moveWeights: { alignSubtree: 0, alignBranch: 0, alignNode: 0, treeScale: 0, branchSlide: 0 } as never,
            bandWidth: Infinity, strictMoves: true, skipSampledHistoriesStorage: true,
        };
        const traj = (t: LogTargetTerm): Promise<string[]> => {
            const hashes: string[] = [];
            return runMCMC(h, {
                ...cfgRun, priorTerms: [t],
                onSampleState: (_hh: History, extra: Map<string, StateSlot>) => {
                    const cc = readSiteClass(extra);
                    const wv = extra.get(BRANCH_SITE_OMEGA_WEIGHT_SLOT)?.value as number[] | undefined;
                    const ov = extra.get(BRANCH_SITE_OMEGA_PARAMS_SLOT)?.value as number[] | undefined;
                    hashes.push(JSON.stringify([...cc].sort()) + '|' + JSON.stringify(wv) + '|' + JSON.stringify(ov));
                },
            } as never).then(() => hashes);
        };
        const [a, b] = await Promise.all([traj(withRepair), traj(noRepair)]);
        expect(a.length).toBeGreaterThan(0);
        expect(a).toEqual(b);
    });
});
