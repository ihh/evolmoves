/**
 * CAT (F2.5) moving-alignment column repair (`\secref{cat-moving-align}`,
 * `ts/cluster/cat-repair.ts`).  Two guards:
 *
 *  1. **Born-seat reverse-density symmetry** (the DB-critical pin): the repair's Hastings
 *     correction makes the DECOUPLED accept exactly reproduce the true CAT target ratio.  I.e.
 *       H_repair + priorDelta(CAT) + (ℓ_base(H') − ℓ_base(H)) == L_CAT(H',z') − L_CAT(H,z),
 *     for any drawn z' — the algebraic statement that the born-seat CRP-projectivity ratio and the
 *     G_0 profile-draw densities cancel the runner's Ewens + Dirichlet prior deltas
 *     (`\eqref{eq:catmovingaccept}`).  A sign error in the repairRatio or the profile-draw terms
 *     breaks it.  Checked on a born-column fixture AND a destroyed-column (class-closing) fixture,
 *     over several RNG seeds (so both the join-existing and open-new-class born-seat paths fire).
 *
 *  2. **Fixed-alignment bit-identicality**: wiring `realignDecoupledFactors` + `onHistoryProposed`
 *     onto the CAT term must not perturb a chain with the alignment moves OFF — a term stripped of
 *     the two new fields drives a byte-identical trajectory.
 */
import { catPoissonPrior, readProfiles, CAT_CLASS_SLOT, CAT_PROFILES_SLOT, CAT_ALPHA_SLOT, CAT_RHO_SLOT } from '../cluster/cat';
import { catColumnChangingRepair, __catRepairInternals__ } from '../cluster/cat-repair';
import { parseTreeAndMSA, History } from '../history';
import { buildClusterContext } from '../cluster/cluster-likelihood';
import { createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { TKF92Params } from '../tkf';
import { ChainState, chainStateFromHistory, StateSlot, LogTargetTerm } from '../priors';
import { runMCMC } from '../mcmc-runner';
import { mersenneTwisterRNG, seededRNG } from '../rng';

const dna = ['a', 'c', 'g', 't'];
function dnaBase(): TKF92Params {
    const map = createDummyAlphabetMapping(dna);
    const eqm = [0.4, 0.3, 0.2, 0.1];
    const Q = new DenseRateMatrix(map, eqm);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, eqm[j]);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda: 0.02, mu: 0.025, r: 0.5 } };
}

const A_PI = 1.0, ALPHA = 0.7;

function historyFrom(rows: [string, string][]): History {
    return parseTreeAndMSA('((A:0.4,B:0.5)P:0.3,C:0.6)R;', new Map(rows), dna).history;
}

/** A 4-taxon history on an explicit topology (for the cross-topology repair identity). */
function historyOn(newick: string, rows: [string, string][]): History {
    return parseTreeAndMSA(newick, new Map(rows), dna).history;
}
const TREE_AB_CD = '((A:0.4,B:0.5)P:0.3,(C:0.6,D:0.5)Q:0.2)R;';   // (A,B)(C,D)
const TREE_AC_BD = '((A:0.4,C:0.5)P:0.3,(B:0.6,D:0.5)Q:0.2)R;';   // NNI swap B<->C

/** Build an old ChainState whose CAT slots assign the columns of `h` to `classOf(colIndex)` with
 *  the given per-class profiles. */
function oldStateWithClasses(h: History, classOf: (i: number) => number, profiles: number[][]): ChainState {
    const st = chainStateFromHistory(h);
    const ctx = buildClusterContext(h);
    const assign = new Map<string, string>();
    ctx.msa.forEach((col, i) => assign.set(ctx.colHash.get(col)!, String(classOf(i))));
    st.extra.set(CAT_CLASS_SLOT, { kind: 'StringMap', value: assign });
    const flat: number[] = [profiles.length];
    for (const p of profiles) flat.push(...p);
    st.extra.set(CAT_PROFILES_SLOT, { kind: 'RealArray', value: flat });
    st.extra.set(CAT_ALPHA_SLOT, { kind: 'RealArray', value: [ALPHA] });
    return st;
}

describe('CAT moving-alignment born-only column repair', () => {
    const base = dnaBase();
    const term = catPoissonPrior(base, { alphaZ: ALPHA, dirichletConc: A_PI });
    const subOverride = term.likelihoodFactorOverrides!.get('substitution-felsenstein')!;
    const P0 = [0.4, 0.3, 0.2, 0.1];
    const P1 = [0.1, 0.2, 0.3, 0.4];

    /** The algebraic DB identity: decoupled accept + repair == true CAT target ratio. */
    async function assertRepairIdentity(oldState: ChainState, hPrime: History, rng: () => number): Promise<void> {
        const { extraPatch, logHR } = catColumnChangingRepair(oldState, hPrime, rng, { base, aPi: A_PI, alphaZ: ALPHA });
        const patched = new Map(oldState.extra);
        for (const [k, v] of extraPatch) patched.set(k, v);

        const lCatNew = await subOverride(hPrime, {} as never, patched);
        const lCatOld = await subOverride(oldState.history, {} as never, oldState.extra);
        const ctxNew = buildClusterContext(hPrime), ctxOld = buildClusterContext(oldState.history);
        const lBaseNew = __catRepairInternals__.baseSubLogL(hPrime, ctxNew, base);
        const lBaseOld = __catRepairInternals__.baseSubLogL(oldState.history, ctxOld, base);
        const priorDelta = term.logProb({ history: hPrime, extra: patched }) - term.logProb(oldState);

        const lhs = logHR + priorDelta + (lBaseNew - lBaseOld);
        const rhs = lCatNew - lCatOld;
        expect(Number.isFinite(lhs)).toBe(true);
        expect(lhs).toBeCloseTo(rhs, 9);
    }

    test('born-column fixture: H\' adds one column (persisting + born, no destroyed)', async () => {
        const h = historyFrom([['A', 'acgt'], ['B', 'acgt'], ['C', 'acgt'], ['P', '****'], ['R', '****']]);
        const hPrime = historyFrom([['A', 'acgtt'], ['B', 'acgtt'], ['C', 'acgtt'], ['P', '*****'], ['R', '*****']]);
        // columns 0..3 of h persist (identical coord keys); column 4 of h' is born.
        for (const seed of [11, 22, 33, 44, 55, 66]) {
            const oldState = oldStateWithClasses(h, (i) => (i < 2 ? 0 : 1), [P0, P1]);
            await assertRepairIdentity(oldState, hPrime, mersenneTwisterRNG(seed));
        }
    });

    test('destroyed-column fixture: H\' drops the singleton-class column (class closes)', async () => {
        const h = historyFrom([['A', 'acgt'], ['B', 'acgt'], ['C', 'acgt'], ['P', '****'], ['R', '****']]);
        const hPrime = historyFrom([['A', 'acg'], ['B', 'acg'], ['C', 'acg'], ['P', '***'], ['R', '***']]);
        // column 3 of h (assigned to singleton class 1) is destroyed ⇒ class 1 closes (revProfileDraws fires).
        for (const seed of [7, 13, 21, 34]) {
            const oldState = oldStateWithClasses(h, (i) => (i === 3 ? 1 : 0), [P0, P1]);
            await assertRepairIdentity(oldState, hPrime, mersenneTwisterRNG(seed));
        }
    });

    // ---- Topology co-sampling (`\secref{cat-topology}`): the repair is move-AGNOSTIC — it diffs by
    // coordinate key, so a TOPOLOGY-changing hPrime (different tree, columns re-keyed by the new canonical
    // internal-node ids) must satisfy the SAME reverse-density identity as an alignment move.  This is the
    // PRIMARY DB proof for topology co-sampling (the flux gate `_stat_db_cat_topology` is the backstop).
    test('topology change (NNI): same leaf columns, ALL re-keyed ⇒ repair identity still holds', async () => {
        const rows: [string, string][] = [['A', 'acgt'], ['B', 'acgt'], ['C', 'acgt'], ['D', 'acgt'], ['P', '****'], ['Q', '****'], ['R', '****']];
        const h = historyOn(TREE_AB_CD, rows);
        const hPrime = historyOn(TREE_AC_BD, rows);   // NNI: internal canonical ids shift ⇒ every column re-keyed
        for (const seed of [3, 8, 15, 27, 41]) {
            const oldState = oldStateWithClasses(h, (i) => (i < 2 ? 0 : 1), [P0, P1]);
            await assertRepairIdentity(oldState, hPrime, mersenneTwisterRNG(seed));
        }
    });

    test('topology change + a born column ⇒ repair identity holds across the tree change', async () => {
        const h = historyOn(TREE_AB_CD, [['A', 'acgt'], ['B', 'acgt'], ['C', 'acgt'], ['D', 'acgt'], ['P', '****'], ['Q', '****'], ['R', '****']]);
        const hPrime = historyOn(TREE_AC_BD, [['A', 'acgtt'], ['B', 'acgtt'], ['C', 'acgtt'], ['D', 'acgtt'], ['P', '*****'], ['Q', '*****'], ['R', '*****']]);
        for (const seed of [5, 19, 33, 47]) {
            const oldState = oldStateWithClasses(h, (i) => (i < 2 ? 0 : 1), [P0, P1]);
            await assertRepairIdentity(oldState, hPrime, mersenneTwisterRNG(seed));
        }
    });

    test('no-column-change ⇒ zero correction (bit-identical repair)', () => {
        const h = historyFrom([['A', 'acgt'], ['B', 'acgt'], ['C', 'acgt'], ['P', '****'], ['R', '****']]);
        const oldState = oldStateWithClasses(h, (i) => (i < 2 ? 0 : 1), [P0, P1]);
        const { logHR } = catColumnChangingRepair(oldState, h, mersenneTwisterRNG(99), { base, aPi: A_PI, alphaZ: ALPHA });
        expect(logHR).toBeCloseTo(0, 12);
    });

    test('fixed-alignment: the repair fields are inert when alignment moves are OFF', async () => {
        const h = historyFrom([['A', 'acgt'], ['B', 'acgt'], ['C', 'acgt'], ['P', '****'], ['R', '****']]);
        const withRepair = catPoissonPrior(base, { alphaZ: ALPHA, dirichletConc: A_PI });
        // A structural clone stripped of the two new fields (same operators/logProb/override object refs).
        const noRepair: LogTargetTerm = { ...withRepair };
        delete (noRepair as { realignDecoupledFactors?: unknown }).realignDecoupledFactors;
        delete (noRepair as { onHistoryProposed?: unknown }).onHistoryProposed;

        // No alignment/topology moves ⇒ onHistoryProposed can never fire; only the CAT term operators run.
        const cfg = {
            seed: 2026, params: base, numIterations: 400,
            moveWeights: { alignSubtree: 0, alignBranch: 0, alignNode: 0, treeScale: 0, branchSlide: 0 } as never,
            bandWidth: Infinity, strictMoves: true, skipSampledHistoriesStorage: true,
        };
        const traj = (term: LogTargetTerm): Promise<string[]> => {
            const hashes: string[] = [];
            return runMCMC(h, {
                ...cfg, priorTerms: [term],
                onSampleState: (_hh: History, extra: Map<string, StateSlot>) => {
                    const cc = extra.get(CAT_CLASS_SLOT)?.value as Map<string, string> | undefined;
                    const prof = readProfiles(extra);
                    hashes.push(JSON.stringify([...(cc ?? new Map())].sort()) + '|' + JSON.stringify(prof));
                },
            } as never).then(() => hashes);
        };
        const [a, b] = await Promise.all([traj(withRepair), traj(noRepair)]);
        expect(a.length).toBeGreaterThan(0);
        expect(a).toEqual(b);
    });
});

// CAT-GTR (`\secref{cat-gtr}`): the born-only repair must satisfy the SAME reverse-density identity with a
// SHARED exchangeability vector ρ in play.  ρ is global (unchanged by the column diff), so it simply enters
// each class matrix Q^(c)=ρ·π^(c); the cancellations are otherwise identical.
describe('CAT-GTR moving-alignment born-only column repair', () => {
    const base = dnaBase();
    const term = catPoissonPrior(base, { alphaZ: ALPHA, dirichletConc: A_PI, gtr: true });
    const subOverride = term.likelihoodFactorOverrides!.get('substitution-felsenstein')!;
    const P0 = [0.4, 0.3, 0.2, 0.1];
    const P1 = [0.1, 0.2, 0.3, 0.4];
    const RHO = [0.5, 0.02, 0.02, 0.02, 0.02, 0.42];   // non-uniform shared exchangeabilities (DNA, M=6)

    /** oldState with CAT classes AND a shared cat.rho slot. */
    function oldStateGtr(h: History, classOf: (i: number) => number, profiles: number[][]): ChainState {
        const st = oldStateWithClasses(h, classOf, profiles);
        st.extra.set(CAT_RHO_SLOT, { kind: 'RealArray', value: [...RHO] });
        return st;
    }

    async function assertRepairIdentityGtr(oldState: ChainState, hPrime: History, rng: () => number): Promise<void> {
        const { extraPatch, logHR } = catColumnChangingRepair(oldState, hPrime, rng, { base, aPi: A_PI, alphaZ: ALPHA });
        const patched = new Map(oldState.extra);   // carries cat.rho forward (repair doesn't touch it)
        for (const [k, v] of extraPatch) patched.set(k, v);
        const lCatNew = await subOverride(hPrime, {} as never, patched);
        const lCatOld = await subOverride(oldState.history, {} as never, oldState.extra);
        const ctxNew = buildClusterContext(hPrime), ctxOld = buildClusterContext(oldState.history);
        const lBaseNew = __catRepairInternals__.baseSubLogL(hPrime, ctxNew, base);
        const lBaseOld = __catRepairInternals__.baseSubLogL(oldState.history, ctxOld, base);
        const priorDelta = term.logProb({ history: hPrime, extra: patched }) - term.logProb(oldState);
        const lhs = logHR + priorDelta + (lBaseNew - lBaseOld);
        const rhs = lCatNew - lCatOld;
        expect(Number.isFinite(lhs)).toBe(true);
        expect(lhs).toBeCloseTo(rhs, 9);
    }

    test('born-column fixture under a shared ρ ⇒ repair identity holds', async () => {
        const h = historyFrom([['A', 'acgt'], ['B', 'acgt'], ['C', 'acgt'], ['P', '****'], ['R', '****']]);
        const hPrime = historyFrom([['A', 'acgtt'], ['B', 'acgtt'], ['C', 'acgtt'], ['P', '*****'], ['R', '*****']]);
        for (const seed of [11, 22, 33, 44]) await assertRepairIdentityGtr(oldStateGtr(h, (i) => (i < 2 ? 0 : 1), [P0, P1]), hPrime, mersenneTwisterRNG(seed));
    });

    test('topology change under a shared ρ ⇒ repair identity holds', async () => {
        const rows: [string, string][] = [['A', 'acgt'], ['B', 'acgt'], ['C', 'acgt'], ['D', 'acgt'], ['P', '****'], ['Q', '****'], ['R', '****']];
        const h = historyOn(TREE_AB_CD, rows);
        const hPrime = historyOn(TREE_AC_BD, rows);
        for (const seed of [7, 21, 34]) await assertRepairIdentityGtr(oldStateGtr(h, (i) => (i < 2 ? 0 : 1), [P0, P1]), hPrime, mersenneTwisterRNG(seed));
    });
});
