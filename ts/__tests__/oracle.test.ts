/**
 * Machine Boss oracle tests.
 *
 * The fixtures under experiments/oracle/fixtures/ are baked offline by
 * experiments/oracle/regenerate.sh, which calls Machine Boss. This test
 * suite consumes the fixtures only — it has zero runtime dependency on
 * boss being installed, and runs in CI like any other Jest suite.
 *
 * Two fixture flavours are checked here:
 *   - raw/*.json: symbolic state machines emitted by boss (no params
 *     bound). Used for structural cross-checks against evolmoves'
 *     TKF92CondPairHMM construction.
 *   - cases/marginal_*.json: numerical Forward log-likelihoods
 *     log P(leaves | tree, params) computed by boss. Used as a future
 *     reference for evolmoves' marginal-over-histories likelihood
 *     (not yet implemented; see doc/plans/experimental-plan.md §2.2).
 *
 * For now, this suite verifies fixture well-formedness and the
 * structural correspondence between boss's branch transducer and
 * evolmoves' 5-state begin/match/insert/delete/end pair HMM. Real
 * numerical comparisons against evolmoves are added incrementally as
 * the marginal-likelihood machinery comes online.
 */
import * as fs from 'fs';
import * as path from 'path';
import { TKF92CondPairHMM, TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import {
    unaryMarginal2LeafLogZ,
    tkf91RootLengthDist,
} from '../marginal';
import { evalBoss, makeContext, BossDefs, BossExpr } from
    '../../experiments/oracle/boss-eval';

const FIXTURE_ROOT = path.join(
    __dirname, '..', '..', 'experiments', 'oracle', 'fixtures'
);

interface BossState {
    n: number;
    id?: unknown;
    trans?: Array<{ to: number; in?: string; out?: string; weight?: BossExpr }>;
}

interface BossMachine {
    state: BossState[];
    defs?: BossDefs;
    cons?: Record<string, unknown>;
}

interface MarginalCase {
    name: string;
    newick: string;
    params: Record<string, number>;
    leaf_lengths: { A: number; B: number };
    leaf_alphabet: 'unary';
    leaf_seq_template: string;
    log_z: number;
    per_alignment: Array<{ alignment: string[]; log_p: number }>;
    oracle: string;
    oracle_version: string;
    boss_command: string;
}

function readMachine(rel: string): BossMachine {
    const p = path.join(FIXTURE_ROOT, 'raw', rel);
    expect(fs.existsSync(p)).toBe(true);
    return JSON.parse(fs.readFileSync(p, 'utf8')) as BossMachine;
}

function readCase(rel: string): MarginalCase {
    const p = path.join(FIXTURE_ROOT, 'cases', rel);
    expect(fs.existsSync(p)).toBe(true);
    return JSON.parse(fs.readFileSync(p, 'utf8')) as MarginalCase;
}

describe('oracle fixtures (raw machines)', () => {
    test('TKF92 root machine has the expected 2-state shape', () => {
        const m = readMachine('root_unary_id.json');
        expect(m.state).toHaveLength(2);
        // State 0 should self-loop (geometric extension) and have a
        // transition to the "stop" state.
        const s0 = m.state[0];
        expect(s0.id).toBe('emit');
        const targets = (s0.trans ?? []).map(t => t.to).sort();
        expect(targets).toEqual([0, 1]);
        expect(m.state[1].id).toBe('stop');
    });

    test('TKF92 branch transducer has the canonical 5-state begin/match/insert/delete/end shape', () => {
        const m = readMachine('branch_unary_id.json');
        expect(m.state).toHaveLength(5);
        const ids = m.state.map(s => String(s.id));
        expect(ids).toEqual(['begin', 'match', 'insert', 'delete', 'end']);

        // Each non-end state should have exactly 4 outgoing transitions:
        // to match, insert, delete, end. This mirrors the 4x5 transition
        // structure of evolmoves' TKF92CondPairHMM.
        for (let i = 0; i < 4; i++) {
            const trans = m.state[i].trans ?? [];
            expect(trans).toHaveLength(4);
            const targets = trans.map(t => t.to).sort();
            expect(targets).toEqual([1, 2, 3, 4]);
        }
        expect(m.state[4].trans ?? []).toEqual([]);
    });

    test('phylo (A,B); composed machine has both leaves represented in weight expressions', () => {
        const m = readMachine('tree_AB_unary_id.json');
        expect(m.state.length).toBeGreaterThan(0);
        const blob = JSON.stringify(m);
        expect(blob).toMatch(/\[A\]/);
        expect(blob).toMatch(/\[B\]/);
        // The composed machine should list per-branch parameters as
        // unbound constants; sanity-check the constraint vector.
        expect(m.cons).toBeDefined();
    });
});

// --------------------------------------------------------------------
// Numerical structural test:
//
// Bind concrete parameters (insRate, delRate, r, t) to boss's symbolic
// branch transducer, evaluate every weight expression to a number, and
// compare to the corresponding entry in evolmoves' TKF92CondPairHMM
// transition matrix. State indexing is identical (begin/match/insert/
// delete/end ↔ S/M/I/D/E = 0..4).
// --------------------------------------------------------------------

function unaryParams(insRate: number, delRate: number, r: number): TKF92Params {
    // For the unary-identity branch transducer the substitution
    // component is a no-op, but evolmoves' TKF92CondPairHMM still
    // requires a RateMatrix. Use a 1x1 identity with eqm = [1].
    const dummyAlph: Alphabet = ['X'];
    const mapping = createDummyAlphabetMapping(dummyAlph);
    const Q = new DenseRateMatrix(mapping, [1]);
    // Default rate matrix is [[0]], which gives exp(Qt) = [[1]] (identity).
    return { sub: Q, indel: { lambda: insRate, mu: delRate, r } };
}

describe('oracle: numerical TKF92 branch transducer (boss vs evolmoves)', () => {
    const machine = readMachine('branch_unary_id.json');
    const cases = [
        { insRate: 0.1, delRate: 0.12, r: 0.5,  t: 0.3 },
        { insRate: 0.2, delRate: 0.5,  r: 0.0,  t: 1.0 },  // TKF91
        { insRate: 0.05, delRate: 0.07, r: 0.9, t: 0.1 },  // long fragments
        { insRate: 0.02, delRate: 0.5, r: 0.5,  t: 2.0 },  // long branch
    ];

    test.each(cases)(
        'all 16 transitions agree to 1e-12 at λ=$insRate μ=$delRate r=$r t=$t',
        ({ insRate, delRate, r, t }) => {
            const params = { insRate, delRate, r, t };
            const ctx = makeContext(params, machine.defs!);

            // boss state index ↔ evolmoves state index is identity:
            // 0=begin/S, 1=match/M, 2=insert/I, 3=delete/D, 4=end/E.
            const evol = new TKF92CondPairHMM(
                unaryParams(insRate, delRate, r), t,
            );
            const T = evol.getTransitionMatrix();

            for (const s of machine.state) {
                if (!s.trans) continue;
                for (const tr of s.trans) {
                    const bossW = evalBoss(tr.weight as BossExpr, ctx);
                    const evolW = T[s.n][tr.to];
                    expect(evolW).toBeCloseTo(bossW, 12);
                }
            }
        },
    );
});

describe('oracle fixtures (numerical cases)', () => {
    const caseDir = path.join(FIXTURE_ROOT, 'cases');
    const files = fs.existsSync(caseDir)
        ? fs.readdirSync(caseDir).filter(f => f.endsWith('.json'))
        : [];

    test('at least one marginal-likelihood case is committed', () => {
        expect(files.length).toBeGreaterThan(0);
    });

    test.each(files)('case %s is well-formed', (f: string) => {
        const c = readCase(f);
        expect(c.name).toBeTruthy();
        expect(c.newick).toMatch(/;\s*$/);
        expect(c.params).toBeDefined();
        expect(c.leaf_lengths).toBeDefined();
        expect(typeof c.log_z).toBe('number');
        expect(Number.isFinite(c.log_z)).toBe(true);
        // log P(.) ≤ 0 (we're in [0,1] probability space).
        expect(c.log_z).toBeLessThanOrEqual(0);
        expect(c.oracle).toBe('machine-boss');
    });

    // Felsenstein-over-alignments marginal: for a 2-leaf tree the
    // marginal P(seq_A, seq_B | tree, params) is the explicit sum
    // over root length k of P_root(k) * F_A(k, |seq_A|; t_A)
    //                            * F_B(k, |seq_B|; t_B),
    // where F_X is the conditional pair HMM Forward likelihood for a
    // length-k unary ancestor and length-|seq_X| descendant.  Boss's
    // `--tkf92-root-unary-id` machine uses the TKF91 κ-geometric root
    // distribution rather than the LaTeX-spec TKF92 ν-modified one,
    // so the test plumbs `tkf91RootLengthDist` to match.
    test.each(files)(
        'unaryMarginal2LeafLogZ matches boss marginal for %s',
        (f: string) => {
            const c = readCase(f);
            const m = c.newick.match(
                /^\(A:([0-9.eE+-]+),B:([0-9.eE+-]+)\);$/,
            );
            if (!m) throw new Error(`unexpected newick: ${c.newick}`);
            const tA = parseFloat(m[1]);
            const tB = parseFloat(m[2]);
            const lambda = c.params['insRate'];
            const mu = c.params['delRate'];
            const r = c.params['r'];
            const lenA = c.leaf_lengths.A;
            const lenB = c.leaf_lengths.B;

            const params = unaryParams(lambda, mu, r);
            const rootDist = tkf91RootLengthDist(lambda, mu);
            // Bump kMax for cases with κ or ν close to 1 (heavy root
            // tails); 200 is plenty even for r ≈ 0.99.
            const logZ = unaryMarginal2LeafLogZ(
                params, tA, tB, lenA, lenB, rootDist, 200,
            );
            // Tolerance: boss formats `--loglike` output with 6
            // significant digits (`-8.04069`-style truncation),
            // compounded across the per-alignment logSumExp in
            // regenerate.sh. 4 decimals (1e-4) is tighter than that
            // accumulation ceiling and a real cross-implementation
            // check; tightening below 5e-5 would require either a
            // patched `boss` that emits full-precision likelihoods or
            // an in-process oracle (e.g. via the boss C++ library).
            expect(logZ).toBeCloseTo(c.log_z, 4);
        },
    );
});
