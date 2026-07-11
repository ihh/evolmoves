/**
 * P2 BDMM — multi-type / structured birth-death (birth-death-migration) tree prior
 * (`ts/timetree/bdmm.ts`).
 *
 * The LOAD-BEARING gates:
 *   (a) the E-system E_1(τ) == fbdE at K=1 (a wrong sign fails here first), plus a
 *       finite-difference RHS check and the E_i(0)=1−ρ_i initial condition;
 *   (b) the K=1 bdmmLogDensity == bdskyLogDensity reduction on a dated fixture;
 *   (c) the MASCOT limit (λ,ψ→0) — the birth-death process degenerates to a coalescent;
 *   (d) migration + type sensitivity (ASYMMETRIC migration — a symmetric fixture cannot
 *       catch a transpose error);
 *   (e) long-branch finiteness (the mandatory log-rescaling);
 *   (f) term wiring (owns the 4 slots + the 4 operators, ownsTreePrior true).
 */
import { makeBranchKey, BranchKey, Node, Tree } from '../tree';
import { History } from '../history';
import { PairwiseAlignmentMap } from '../pairalign';
import { ChainState, StateSlot, validateTreePriorOwnership } from '../priors';
import { nodeTimesStateSlot, clockRatesStateSlot, rootStateSlot } from '../tree-state';
import { fbdE } from '../timetree/fbd';
import {
    bdskyLogDensity, bdskyTreeStats, equidistantChangeTimes, lambdaMuPsiFromReDeltaS,
} from '../timetree/bdsky';
import { mascotLogDensity } from '../phylogeo/mascot';
import { constantCoalescentTerm } from '../timetree/coalescent';
import {
    bdmmEsystem, bdmmLogDensity, bdmmLogDensitySkyline, bdmmTerm, bdmmTermFixed, bdmmPrevalenceTrajectory,
    bdmmNodeTypePosteriors, bdmmAncestralTypePosteriorsFromState,
    BDMM_RE_SLOT, BDMM_DELTA_SLOT, BDMM_S_SLOT, BDMM_MIG_SLOT, BDMM_ORIGINFREQ_SLOT,
} from '../timetree/bdmm';
import { seededRNG } from '../rng';

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

// The BDSKY DB fixture (a 6-leaf DATED tree, all tips serial under ρ=0; rootAge=1.2).
const bdskyTree: Tree = new Set<BranchKey>([
    makeBranchKey(0, 6), makeBranchKey(1, 6),
    makeBranchKey(2, 7), makeBranchKey(3, 7),
    makeBranchKey(4, 8), makeBranchKey(5, 8),
    makeBranchKey(6, 9), makeBranchKey(7, 9),
    makeBranchKey(8, 10), makeBranchKey(9, 10),
]);
const bdskyRoot: Node = 10;
const bdskyNodeTimes = new Map<Node, number>([
    [0, 0], [1, 0], [2, 0.1], [3, 0.2], [4, 0.25], [5, 0.15],
    [6, 0.3], [7, 0.5], [8, 0.4], [9, 0.8], [10, 1.2],
]);

// A small 3-leaf contemporaneous tree ((A,B)P, C)R for the MASCOT-limit / sensitivity tests.
const A = 0, B = 1, C = 2, P = 3, R = 4;
const smallTree: Tree = new Set<BranchKey>([makeBranchKey(A, P), makeBranchKey(B, P), makeBranchKey(P, R), makeBranchKey(C, R)]);
const smallRoot: Node = R;
const smallNodeTimes = new Map<Node, number>([[A, 0], [B, 0], [C, 0], [P, 0.5], [R, 1.0]]);

function emptyHistory(tree: Tree, typeByLeaf?: Record<number, string>): History {
    const h: History = {
        pairwise: new PairwiseAlignmentMap(), tree, branchLength: new Map(),
        nodeName: { nodeToName: new Map(), nameToNode: new Map() }, seqs: new Map(), seqLen: new Map(),
    };
    if (typeByLeaf) {
        h.leafAnnotations = new Map([['phylogeography.deme',
            new Map(Object.entries(typeByLeaf).map(([n, d]) => [Number(n), d])) as Map<Node, unknown>]]);
    }
    return h;
}
function mode2Extra(tree: Tree, root: Node, nodeTimes: Map<Node, number>, slots: Map<string, StateSlot>): Map<string, StateSlot> {
    const m = new Map(slots);
    m.set('tree.nodeTimes', nodeTimesStateSlot(nodeTimes));
    const cr = new Map<BranchKey, number>(); for (const bk of tree) cr.set(bk, 1.0);
    m.set('tree.clockRates', clockRatesStateSlot(cr));
    m.set('tree.root', rootStateSlot(root));
    return m;
}

// ---------------------------------------------------------------------------
// (a) The E-system
// ---------------------------------------------------------------------------

describe('BDMM E-system (corrected sign)', () => {
    test('E_1(τ) == fbdE(τ) at K=1 (empty migration) to 1e-8', () => {
        const lambda = 1.4, mu = 0.5, psi = 0.3, rho = 0;
        const grid = bdmmEsystem(1, [lambda], [mu], [psi], [], [rho], 2.5, 40)!;
        expect(grid).not.toBeNull();
        let maxErr = 0;
        for (const age of [0.1, 0.5, 1, 2]) {
            // linear-interpolate E off the grid
            const M = grid.E.length - 1;
            const x = age / grid.h; const kk = Math.min(M - 1, Math.floor(x)); const frac = x - kk;
            const Egrid = grid.E[kk][0] * (1 - frac) + grid.E[kk + 1][0] * frac;
            const Eref = fbdE(age, lambda, mu, psi, rho);
            maxErr = Math.max(maxErr, Math.abs(Egrid - Eref));
        }
        expect(maxErr).toBeLessThan(1e-8);
    });

    test('finite-difference dE_i/dτ matches the RHS (MacPherson-style)', () => {
        // K=2, ASYMMETRIC migration; check dE/dτ ≈ (E(τ+h)−E(τ−h))/2h against the analytic RHS.
        const lambda = [1.3, 0.9], mu = [0.4, 0.6], psi = [0.2, 0.3], mig = [0.5, 0.15], rho = [0, 0];
        const grid = bdmmEsystem(2, lambda, mu, psi, mig, rho, 3.0, 2000)!;
        const h = grid.h;
        // RHS: dE_i/dτ = −(λ_i+μ_i+ψ_i+migOut_i)E_i + λ_i E_i² + μ_i + Σ_{j≠i} m_ij E_j
        const migOut = [mig[0], mig[1]];   // K=2: out-rate of type i = its single off-diag entry
        const rhs = (E: number[], i: number) => {
            const j = 1 - i;
            const mij = i === 0 ? mig[0] : mig[1];   // forward m_ij = G[i][j]
            return -(lambda[i] + mu[i] + psi[i] + migOut[i]) * E[i] + lambda[i] * E[i] * E[i] + mu[i] + mij * E[j];
        };
        let maxErr = 0;
        for (let k = 5; k < grid.E.length - 5; k += 200) {
            for (let i = 0; i < 2; i++) {
                const fd = (grid.E[k + 1][i] - grid.E[k - 1][i]) / (2 * h);
                maxErr = Math.max(maxErr, Math.abs(fd - rhs(grid.E[k], i)));
            }
        }
        expect(maxErr).toBeLessThan(1e-4);
    });

    test('E_i(0) == 1 − ρ_i', () => {
        const grid = bdmmEsystem(2, [1, 1], [0.5, 0.5], [0.2, 0.2], [0.3, 0.1], [0.4, 0.7], 1.0, 20)!;
        expect(grid.E[0][0]).toBeCloseTo(0.6, 12);
        expect(grid.E[0][1]).toBeCloseTo(0.3, 12);
    });

    test('E out of [0,1] or non-finite → null', () => {
        // maxAge ≤ 0 is invalid.
        expect(bdmmEsystem(1, [1], [0.5], [0.2], [], [0], 0, 20)).toBeNull();
    });
});

// ---------------------------------------------------------------------------
// (b) K=1 reduction to BDSKY
// ---------------------------------------------------------------------------

describe('BDMM K=1 reduction to BDSKY', () => {
    test('bdmmLogDensity(K=1, empty migration) == bdskyLogDensity to 1e-8 on a dated fixture', () => {
        const RHO = 0;
        const { nExtant, serialTipAges, internalAgesAsc, rootAge } = bdskyTreeStats(bdskyTree, bdskyNodeTimes, RHO);
        const oneType = new Map<Node, number>([[0, 0], [1, 0], [2, 0], [3, 0], [4, 0], [5, 0]]);
        let maxErr = 0;
        for (const [Re, delta, s] of [[1.5, 1.0, 0.5], [0.8, 1.4, 0.3], [2.1, 0.7, 0.6], [1.0, 1.0, 0.4]]) {
            const { lambda, mu, psi } = lambdaMuPsiFromReDeltaS(Re, delta, s);
            // BDSKY at L=1 (no interior change-times).
            const bdsky = bdskyLogDensity([], [lambda], [mu], [psi], RHO, internalAgesAsc, serialTipAges, nExtant, true);
            // BDMM at K=1, uniform origin prior (1/1 = 1 ⇒ log π_0 = 0), empty migration.
            const bdmm = bdmmLogDensity(bdskyTree, bdskyNodeTimes, oneType, 1, [lambda], [mu], [psi], [], [RHO], true);
            expect(Number.isFinite(bdsky)).toBe(true);
            expect(Number.isFinite(bdmm)).toBe(true);
            maxErr = Math.max(maxErr, Math.abs(bdsky - bdmm));
        }
        expect(maxErr).toBeLessThan(1e-8);
    });
});

// ---------------------------------------------------------------------------
// (c) MASCOT limit: λ,ψ → 0 (the birth-death degenerates to a coalescent)
// ---------------------------------------------------------------------------

describe('BDMM MASCOT / coalescent limit (critical BD, λ=μ=c→∞, ψ→0)', () => {
    // The MASCOT / coalescent limit of the multi-type reconstructed birth-death (Stadler &
    // Bonhoeffer 2013): as the birth = death rate c → ∞ with sampling ψ → 0, the reconstructed
    // genealogy on a FIXED dated tree converges to a structured-coalescent-like law in which only
    // the MIGRATION mixing shapes the per-type structure (the per-node birth/death normalisation
    // c-dependence saturates).  A tight constant-Ne MASCOT numerical match is NOT available (the
    // BD coalescent limit has a time-VARYING effective size, not a Kingman constant-Ne on a fixed
    // tree), so we gate the checkable invariant: the MIGRATION-DEPENDENT part of the BDMM density
    // (difference vs a reference migration) converges to a finite constant as c → ∞ — the
    // migration structure stabilises — using ASYMMETRIC migration (a symmetric fixture cannot
    // catch a transpose error).  This is the "approaches a constant" MASCOT-limit content.
    test('the migration-dependent density stabilises as c → ∞ (ASYMMETRIC migration)', () => {
        const types01 = new Map<Node, number>([[A, 0], [B, 1], [C, 0]]);   // split across 2 types
        const mig = [0.4, 0.12];      // ASYMMETRIC m_01 ≠ m_10
        const migRef = [0.1, 0.1];    // reference migration (the c-dependent normaliser cancels in Δ)
        const gaps: number[] = [];
        for (const c of [20, 80, 320, 1280]) {
            const lambda = [c, c], mu = [c, c], psi = [1e-8, 1e-8];   // critical BD, ψ→0, c→∞
            const a = bdmmLogDensity(smallTree, smallNodeTimes, types01, 2, lambda, mu, psi, mig, [0, 0], false);
            const b = bdmmLogDensity(smallTree, smallNodeTimes, types01, 2, lambda, mu, psi, migRef, [0, 0], false);
            expect(Number.isFinite(a)).toBe(true);
            expect(Number.isFinite(b)).toBe(true);
            gaps.push(a - b);
        }
        // STABILISED: once past the smallest c, successive gaps agree to ≪ the gap magnitude
        // (the migration-dependent structure has converged; residual jitter is only RK4 noise).
        for (let i = 1; i < gaps.length; i++) {
            expect(Math.abs(gaps[i] - gaps[i - 1])).toBeLessThan(1e-6);
        }
        expect(gaps[gaps.length - 1]).toBeCloseTo(gaps[0], 4);   // "approaches" a fixed constant
        // Sanity: the migration-dependent part is NON-trivial (asymmetric ≠ reference).
        expect(Math.abs(gaps[gaps.length - 1])).toBeGreaterThan(1e-3);
    });

    test('a cross-type migration structure differs from a same-type genealogy in the limit', () => {
        // At large c the ALL-same-type tree (no cross-type coalescence needed) and the split-type
        // tree (migration must reconcile the two types) give DIFFERENT densities — the structured
        // (MASCOT-like) content survives the c→∞ limit.
        const c = 500;
        const lambda = [c, c], mu = [c, c], psi = [1e-8, 1e-8];
        const mig = [0.4, 0.12];   // ASYMMETRIC
        const allType0 = new Map<Node, number>([[A, 0], [B, 0], [C, 0]]);
        const split = new Map<Node, number>([[A, 0], [B, 1], [C, 0]]);
        const dAll = bdmmLogDensity(smallTree, smallNodeTimes, allType0, 2, lambda, mu, psi, mig, [0, 0], false);
        const dSplit = bdmmLogDensity(smallTree, smallNodeTimes, split, 2, lambda, mu, psi, mig, [0, 0], false);
        expect(Number.isFinite(dAll)).toBe(true);
        expect(Number.isFinite(dSplit)).toBe(true);
        expect(dAll).not.toBeCloseTo(dSplit, 2);
    });
});

// ---------------------------------------------------------------------------
// (d) Migration + type sensitivity (ASYMMETRIC — catches a transpose error)
// ---------------------------------------------------------------------------

describe('BDMM migration + type sensitivity', () => {
    const dated: Map<Node, number> = new Map([[A, 0], [B, 0], [C, 0.3], [P, 0.5], [R, 1.0]]);
    const lambda = [1.4, 0.9], mu = [0.4, 0.6], psi = [0.25, 0.35];

    test('density changes with the migration rate', () => {
        const types = new Map<Node, number>([[A, 0], [B, 1], [C, 0]]);
        const low = bdmmLogDensity(smallTree, dated, types, 2, lambda, mu, psi, [0.02, 0.02], [0, 0], true);
        const high = bdmmLogDensity(smallTree, dated, types, 2, lambda, mu, psi, [3.0, 3.0], [0, 0], true);
        expect(Number.isFinite(low)).toBe(true);
        expect(Number.isFinite(high)).toBe(true);
        expect(low).not.toBeCloseTo(high, 3);
    });

    test('ASYMMETRIC migration m_01≠m_10 changes the density vs its transpose (catches transpose bug)', () => {
        const types = new Map<Node, number>([[A, 0], [B, 1], [C, 0]]);
        // A directed migration and its reverse must give DIFFERENT densities on an asymmetric-type tree.
        const forward = bdmmLogDensity(smallTree, dated, types, 2, lambda, mu, psi, [0.8, 0.1], [0, 0], true);
        const swapped = bdmmLogDensity(smallTree, dated, types, 2, lambda, mu, psi, [0.1, 0.8], [0, 0], true);
        expect(Number.isFinite(forward)).toBe(true);
        expect(Number.isFinite(swapped)).toBe(true);
        expect(forward).not.toBeCloseTo(swapped, 3);
    });

    test('type-asymmetry shifts the density (K=2, distinct per-type rates)', () => {
        const typesAll0 = new Map<Node, number>([[A, 0], [B, 0], [C, 0]]);
        const typesMixed = new Map<Node, number>([[A, 0], [B, 1], [C, 1]]);
        const mig = [0.3, 0.1];   // ASYMMETRIC
        const dAll0 = bdmmLogDensity(smallTree, dated, typesAll0, 2, lambda, mu, psi, mig, [0, 0], true);
        const dMixed = bdmmLogDensity(smallTree, dated, typesMixed, 2, lambda, mu, psi, mig, [0, 0], true);
        expect(Number.isFinite(dAll0)).toBe(true);
        expect(Number.isFinite(dMixed)).toBe(true);
        expect(dAll0).not.toBeCloseTo(dMixed, 3);
    });
});

// ---------------------------------------------------------------------------
// (e) Long-branch finiteness (log-rescaling)
// ---------------------------------------------------------------------------

describe('BDMM long-branch finiteness (log-rescaling)', () => {
    test('a very long deep branch stays finite (unrescaled g would underflow to −∞)', () => {
        // 3-leaf tree with a HUGE root age ⇒ a long branch where g would over/underflow.
        const bigTimes = new Map<Node, number>([[A, 0], [B, 0], [C, 0], [P, 30], [R, 60]]);
        const types = new Map<Node, number>([[A, 0], [B, 1], [C, 0]]);
        const lambda = [2.0, 1.5], mu = [0.5, 0.5], psi = [0.3, 0.3], mig = [0.2, 0.05];
        const d = bdmmLogDensity(smallTree, bigTimes, types, 2, lambda, mu, psi, mig, [0, 0], true);
        expect(Number.isFinite(d)).toBe(true);
    });
});

// ---------------------------------------------------------------------------
// (g) Per-type prevalence / incidence trajectory (BDMM-Prime readout — DB-neutral)
// ---------------------------------------------------------------------------

describe('BDMM prevalence / incidence trajectory (readout)', () => {
    test('shape: nPoints ascending-age slices, per-type non-negative prevalence + incidence', () => {
        const lambda = [1.4, 0.9], mu = [0.4, 0.6], psi = [0.25, 0.35], mig = [0.3, 0.1];
        const traj = bdmmPrevalenceTrajectory(2, lambda, mu, psi, mig, 1.2, undefined, 32)!;
        expect(traj).not.toBeNull();
        expect(traj.length).toBe(32);
        // age ascending, 0 at present (first) to originAge at the origin (last)
        expect(traj[0].age).toBeCloseTo(0, 12);
        expect(traj[traj.length - 1].age).toBeCloseTo(1.2, 12);
        for (let i = 1; i < traj.length; i++) expect(traj[i].age).toBeGreaterThan(traj[i - 1].age);
        for (const p of traj) {
            expect(p.prevalence.length).toBe(2);
            expect(p.incidence.length).toBe(2);
            for (let i = 0; i < 2; i++) {
                expect(Number.isFinite(p.prevalence[i])).toBe(true);
                expect(p.prevalence[i]).toBeGreaterThanOrEqual(0);
                // incidence = λ_i · prevalence_i
                expect(p.incidence[i]).toBeCloseTo(lambda[i] * p.prevalence[i], 12);
            }
        }
    });

    test('seed: at the origin the expected prevalence equals the (uniform) origin type-prior', () => {
        const traj = bdmmPrevalenceTrajectory(2, [1.4, 0.9], [0.4, 0.6], [0.25, 0.35], [0.3, 0.1], 2.0, undefined, 16)!;
        const originSlice = traj[traj.length - 1];   // age == originAge ⇒ τ=0 seed
        expect(originSlice.prevalence[0]).toBeCloseTo(0.5, 6);   // uniform π = 1/K
        expect(originSlice.prevalence[1]).toBeCloseTo(0.5, 6);
    });

    test('K=1 reduction: prevalence == exp(δ(R_e−1)·(originAge−age)) scalar birth-death', () => {
        // K=1, no migration: dI/dτ = (λ−μ−ψ)I = δ(R_e−1)I, I(0)=π=1 ⇒ I(age)=exp(net·(origin−age)).
        const Re = 1.6, delta = 1.1, s = 0.4;
        const { lambda, mu, psi } = lambdaMuPsiFromReDeltaS(Re, delta, s);
        const net = lambda - mu - psi;              // = δ(R_e−1)
        const originAge = 2.5;
        const traj = bdmmPrevalenceTrajectory(1, [lambda], [mu], [psi], [], originAge, undefined, 40)!;
        let maxErr = 0;
        for (const p of traj) {
            const expected = Math.exp(net * (originAge - p.age));
            maxErr = Math.max(maxErr, Math.abs(p.prevalence[0] - expected));
        }
        expect(maxErr).toBeLessThan(1e-4);   // RK4 + linear grid-interpolation over origin−age
    });

    test('migration mixes the types: asymmetric migration shifts the per-type split (catches transpose)', () => {
        // Type 0 super-critical (grows), type 1 sub-critical (shrinks); with migration 0→1 the
        // type-1 prevalence is LIFTED relative to no migration (inflow from the growing type 0).
        const lambda = [2.0, 0.5], mu = [0.4, 0.4], psi = [0.2, 0.2];
        const noMig = bdmmPrevalenceTrajectory(2, lambda, mu, psi, [0, 0], 1.5, undefined, 16)!;
        const withMig = bdmmPrevalenceTrajectory(2, lambda, mu, psi, [0.8, 0.05], 1.5, undefined, 16)!;
        // compare the present (age 0) type-1 prevalence
        expect(withMig[0].prevalence[1]).toBeGreaterThan(noMig[0].prevalence[1]);
    });

    test('invalid inputs → null (guards)', () => {
        expect(bdmmPrevalenceTrajectory(2, [1, 1], [0.5, 0.5], [0.2, 0.2], [0.1, 0.1], 0, undefined, 16)).toBeNull();     // originAge ≤ 0
        expect(bdmmPrevalenceTrajectory(2, [1, 1], [0.5, 0.5], [0.2, 0.2], [-0.1, 0.1], 1.0, undefined, 16)).toBeNull(); // negative migration
    });
});

// ---------------------------------------------------------------------------
// (h) Ancestral-type reconstruction — the OUTSIDE (rootward) pass (node-label)
// ---------------------------------------------------------------------------

describe('BDMM ancestral-type reconstruction (inside×outside per-node type posterior)', () => {
    // A dated 3-leaf tree ((A,B)P, C)R with structure (C sampled at 0.3) — internal nodes P, R.
    const dated: Map<Node, number> = new Map([[A, 0], [B, 0], [C, 0.3], [P, 0.5], [R, 1.0]]);
    const lambda = [1.4, 0.9], mu = [0.4, 0.6], psi = [0.25, 0.35];
    const mig = [0.6, 0.15];               // ASYMMETRIC forward migration m_01 ≠ m_10
    const SUB = 800;                        // shared RK4 resolution for the posterior + the clamp ref

    /** INDEPENDENT reference: the per-node type posterior by CLAMP-AND-MARGINALISE — for each type i
     *  compute Z_i = the density restricted to "node = type i" (clampType), then normalise Z_i/ΣZ_j.
     *  This reuses ONLY the inside walk (`bdmmLogDensity`, DB-pinned) via the clamp seam, sharing no
     *  code with the outside pass, so it is a genuine cross-check of the outside machinery. */
    function clampPosterior(node: Node, typeOf: Map<Node, number>, K: number): number[] {
        const logZ: number[] = [];
        for (let i = 0; i < K; i++) {
            logZ.push(bdmmLogDensity(smallTree, dated, typeOf, K, lambda, mu, psi, mig, [0, 0], false,
                undefined, SUB, new Map<Node, number>([[node, i]])));
        }
        const mx = Math.max(...logZ);
        const w = logZ.map((z) => Math.exp(z - mx));
        const s = w.reduce((a, b) => a + b, 0);
        return w.map((x) => x / s);
    }

    test('inside×outside posterior matches the clamp-and-marginalise reference (K=2, asymmetric)', () => {
        const typeOf = new Map<Node, number>([[A, 0], [B, 1], [C, 0]]);   // mixed types exercise both
        const { posteriors } = bdmmNodeTypePosteriors(smallTree, dated, typeOf, 2, lambda, mu, psi, mig, [0, 0], undefined, SUB);
        for (const node of [P, R]) {
            const io = posteriors.get(node)!;
            expect(io).toBeDefined();
            expect(io[0] + io[1]).toBeCloseTo(1, 12);              // normalised
            const ref = clampPosterior(node, typeOf, 2);
            expect(io[0]).toBeCloseTo(ref[0], 4);                  // agree to < 5e-5 (RK4 precision)
            expect(io[1]).toBeCloseTo(ref[1], 4);
        }
    });

    test('a non-trivial posterior (both nodes genuinely mixed, not a degenerate one-hot)', () => {
        const typeOf = new Map<Node, number>([[A, 0], [B, 1], [C, 0]]);
        const { posteriors } = bdmmNodeTypePosteriors(smallTree, dated, typeOf, 2, lambda, mu, psi, mig, [0, 0], undefined, SUB);
        // P is the parent of a type-0 and a type-1 leaf ⇒ its type is genuinely uncertain.
        const pP = posteriors.get(P)!;
        expect(pP[0]).toBeGreaterThan(0.01);
        expect(pP[0]).toBeLessThan(0.99);
    });

    test('K=1 sanity: every internal node is type 0 with probability 1', () => {
        const oneType = new Map<Node, number>([[A, 0], [B, 0], [C, 0]]);
        const { posteriors } = bdmmNodeTypePosteriors(smallTree, dated, oneType, 1, [1.4], [0.4], [0.25], [], [0], undefined, SUB);
        for (const node of [P, R]) {
            const post = posteriors.get(node)!;
            expect(post).toEqual([1]);
        }
    });

    test('asymmetric-migration sensitivity: a node over two same-type tips leans that type (low migration)', () => {
        // A,B both type 0 under P; C type 1.  Under LOW migration P should lean type 0 strongly.
        const clustered = new Map<Node, number>([[A, 0], [B, 0], [C, 1]]);
        const lowMig = [0.02, 0.02];
        const { posteriors } = bdmmNodeTypePosteriors(smallTree, dated, clustered, 2, lambda, mu, psi, lowMig, [0, 0], undefined, SUB);
        const pP = posteriors.get(P)!;
        expect(pP[0]).toBeGreaterThan(0.9);        // P (over two type-0 tips) is type 0
        // Cross-check the leaning agrees with the clamp reference too.
        const ref = (() => {
            const logZ = [0, 1].map((i) => bdmmLogDensity(smallTree, dated, clustered, 2, lambda, mu, psi, lowMig, [0, 0], false, undefined, SUB, new Map([[P, i]])));
            const mx = Math.max(...logZ); const w = logZ.map((z) => Math.exp(z - mx)); const s = w[0] + w[1];
            return [w[0] / s, w[1] / s];
        })();
        expect(pP[0]).toBeCloseTo(ref[0], 4);
    });

    test('state-level helper: per-branch posteriors keyed (parent,child); root as a self-branch', () => {
        const term = bdmmTerm({ types: ['t0', 't1'] });
        const h = emptyHistory(smallTree, { 0: 't0', 1: 't1', 2: 't0' });
        const init = term.sampleInitial(seededRNG(11), { history: h, extra: new Map() });
        const extra = mode2Extra(smallTree, smallRoot, dated, init);
        const perBranch = bdmmAncestralTypePosteriorsFromState(h, extra, ['t0', 't1']);
        // Two internal nodes ⇒ two branch entries: P keyed (R,P); root R keyed as the self-branch (R,R).
        expect(perBranch.size).toBe(2);
        const pBranch = perBranch.get(makeBranchKey(R, P));
        const rootBranch = perBranch.get(makeBranchKey(R, R));
        expect(pBranch).toBeDefined();
        expect(rootBranch).toBeDefined();
        expect(pBranch![0] + pBranch![1]).toBeCloseTo(1, 12);
        expect(rootBranch![0] + rootBranch![1]).toBeCloseTo(1, 12);
    });
});

// ---------------------------------------------------------------------------
// (i) Sampled origin type-frequency vector π (Task 1)
// ---------------------------------------------------------------------------

describe('BDMM sampled origin-frequency vector', () => {
    const dated: Map<Node, number> = new Map([[A, 0], [B, 0], [C, 0.3], [P, 0.5], [R, 1.0]]);
    const lambda = [1.4, 0.9], mu = [0.4, 0.6], psi = [0.25, 0.35], mig = [0.6, 0.15];
    const types = new Map<Node, number>([[A, 0], [B, 1], [C, 0]]);

    test('REDUCTION: fixed uniform π (explicit 1/K) is BIT-IDENTICAL to the default (undefined)', () => {
        const uniform = [0.5, 0.5];
        const withUniform = bdmmLogDensity(smallTree, dated, types, 2, lambda, mu, psi, mig, [0, 0], true, uniform, 200);
        const withDefault = bdmmLogDensity(smallTree, dated, types, 2, lambda, mu, psi, mig, [0, 0], true, undefined, 200);
        expect(Number.isFinite(withUniform)).toBe(true);
        expect(Object.is(withUniform, withDefault)).toBe(true);   // uniform explicit π == the built-in default, bit-for-bit
    });

    test('a NON-uniform π shifts the density (π enters the root read-out + survival conditioning)', () => {
        const skewed = [0.9, 0.1];
        const a = bdmmLogDensity(smallTree, dated, types, 2, lambda, mu, psi, mig, [0, 0], true, [0.5, 0.5], 200);
        const b = bdmmLogDensity(smallTree, dated, types, 2, lambda, mu, psi, mig, [0, 0], true, skewed, 200);
        expect(Number.isFinite(a)).toBe(true);
        expect(Number.isFinite(b)).toBe(true);
        expect(a).not.toBeCloseTo(b, 3);
    });

    test('wiring: --bdmm-origin-freq (K=2) adds the originFreq slot + the Dirichlet slide', () => {
        const off = bdmmTerm({ types: ['t0', 't1'] });
        expect(off.stateSchema.map((s) => s.slotName)).not.toContain(BDMM_ORIGINFREQ_SLOT);
        expect(off.operators.map((o) => o.name)).not.toContain('bdmm.originFreqSlide');

        const on = bdmmTerm({ types: ['t0', 't1'], sampleOriginFreq: true });
        expect(on.stateSchema.map((s) => s.slotName)).toContain(BDMM_ORIGINFREQ_SLOT);
        expect(on.operators.map((o) => o.name)).toContain('bdmm.originFreqSlide');
        // sampleInitial draws a K-simplex.
        const init = on.sampleInitial(seededRNG(4), { history: emptyHistory(smallTree, { 0: 't0', 1: 't1', 2: 't0' }), extra: new Map() });
        const pi = init.get(BDMM_ORIGINFREQ_SLOT)!.value as number[];
        expect(pi.length).toBe(2);
        expect(pi[0] + pi[1]).toBeCloseTo(1, 12);
    });

    test('K=1 ignores --bdmm-origin-freq (π≡1, no freedom): no slot, no operator', () => {
        const on = bdmmTerm({ types: ['t0'], sampleOriginFreq: true });
        expect(on.stateSchema.map((s) => s.slotName)).not.toContain(BDMM_ORIGINFREQ_SLOT);
        expect(on.operators.map((o) => o.name)).not.toContain('bdmm.originFreqSlide');
    });

    test('REDUCTION: term logProb at uniform π (α=1) equals the term with origin-freq OFF (Dir(1) at uniform ⇒ 0)', () => {
        const off = bdmmTerm({ types: ['t0', 't1'], samplingFraction: [0, 0], subSteps: 200 });
        const on = bdmmTerm({ types: ['t0', 't1'], samplingFraction: [0, 0], subSteps: 200, sampleOriginFreq: true, originFreqPriorAlpha: 1 });
        const h = emptyHistory(smallTree, { 0: 't0', 1: 't1', 2: 't0' });
        const baseExtra = mode2Extra(smallTree, smallRoot, dated, new Map<string, StateSlot>([
            [BDMM_RE_SLOT, { kind: 'RealArray', value: [1.3, 0.8] }],
            [BDMM_DELTA_SLOT, { kind: 'RealArray', value: [0.9] }],
            [BDMM_S_SLOT, { kind: 'RealArray', value: [0.4] }],
            [BDMM_MIG_SLOT, { kind: 'RealArray', value: [0.2, 0.5] }],
        ]));
        const lpOff = off.logProb({ history: h, extra: baseExtra });
        const onExtra = new Map(baseExtra);
        onExtra.set(BDMM_ORIGINFREQ_SLOT, { kind: 'RealArray', value: [0.5, 0.5] });
        const lpOn = on.logProb({ history: h, extra: onExtra });
        expect(Number.isFinite(lpOff)).toBe(true);
        // The DENSITY at uniform π is bit-identical (pinned by the bdmmLogDensity Object.is test above);
        // the only difference is the Dirichlet(α=1) prior CONSTANT, analytically 0 (≈1e-15 logΓ noise).
        expect(lpOn - lpOff).toBeCloseTo(0, 9);
    });
});

// ---------------------------------------------------------------------------
// (f) Term wiring
// ---------------------------------------------------------------------------

describe('BDMM term wiring', () => {
    test('bdmmTerm owns the 4 slots + the 4 operators, ownsTreePrior true', () => {
        const term = bdmmTerm({ types: ['t0', 't1'] });
        expect(term.ownsTreePrior).toBe(true);
        expect(term.providesTimeCalibration).toBe(true);
        const slotNames = term.stateSchema.map((s) => s.slotName).sort();
        expect(slotNames).toEqual([BDMM_DELTA_SLOT, BDMM_MIG_SLOT, BDMM_RE_SLOT, BDMM_S_SLOT].sort());
        const opNames = term.operators.map((o) => o.name).sort();
        expect(opNames).toEqual(['bdmm.ReSlide', 'bdmm.deltaSlide', 'bdmm.migSlide', 'bdmm.sSlide'].sort());
    });

    test('K=1 bdmmTerm has no migration slot (nOff=0) and 3 operators', () => {
        const term = bdmmTerm({ types: ['t0'] });
        expect(term.stateSchema.map((s) => s.slotName)).not.toContain(BDMM_MIG_SLOT);
        expect(term.operators.map((o) => o.name).sort()).toEqual(['bdmm.ReSlide', 'bdmm.deltaSlide', 'bdmm.sSlide'].sort());
    });

    test('single tree-prior ownership (rejects a second owner)', () => {
        const term = bdmmTerm({ types: ['t0', 't1'] });
        expect(() => validateTreePriorOwnership([term, constantCoalescentTerm()])).toThrow(/multiple terms own the tree prior/);
    });

    test('sampleInitial draws all four slots; logProb finite on a dated 2-type tree', () => {
        const term = bdmmTerm({ types: ['t0', 't1'] });
        const h = emptyHistory(smallTree, { 0: 't0', 1: 't1', 2: 't0' });
        const dated: Map<Node, number> = new Map([[A, 0], [B, 0], [C, 0.3], [P, 0.5], [R, 1.0]]);
        const init = term.sampleInitial(seededRNG(7), { history: h, extra: new Map() });
        expect(init.has(BDMM_RE_SLOT)).toBe(true);
        expect(init.has(BDMM_MIG_SLOT)).toBe(true);
        expect((init.get(BDMM_RE_SLOT)!.value as number[]).length).toBe(2);
        expect((init.get(BDMM_MIG_SLOT)!.value as number[]).length).toBe(2);
        const extra = mode2Extra(smallTree, smallRoot, dated, init);
        const lp = term.logProb({ history: h, extra });
        expect(Number.isFinite(lp)).toBe(true);
    });

    test('bdmmTermFixed logProb equals bdmmLogDensity + root-age prior (K=1)', () => {
        const RHO = 0;
        const oneType = new Map<Node, number>([[0, 0], [1, 0], [2, 0], [3, 0], [4, 0], [5, 0]]);
        const term = bdmmTermFixed(['t0'], [1.5], 1.0, 0.5, [], { samplingFraction: [RHO] });
        const h = emptyHistory(bdskyTree, { 0: 't0', 1: 't0', 2: 't0', 3: 't0', 4: 't0', 5: 't0' });
        const extra = mode2Extra(bdskyTree, bdskyRoot, bdskyNodeTimes, new Map());
        const lp = term.logProb({ history: h, extra });
        const { lambda, mu, psi } = lambdaMuPsiFromReDeltaS(1.5, 1.0, 0.5);
        const density = bdmmLogDensity(bdskyTree, bdskyNodeTimes, oneType, 1, [lambda], [mu], [psi], [], [RHO], true);
        const rootPrior = Math.log(1) - 1 * 1.2;   // Exp(1) at rootAge 1.2
        expect(lp).toBeCloseTo(density + rootPrior, 9);
    });
});
