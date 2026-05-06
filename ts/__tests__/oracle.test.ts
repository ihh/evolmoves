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

const FIXTURE_ROOT = path.join(
    __dirname, '..', '..', 'experiments', 'oracle', 'fixtures'
);

interface BossState {
    n: number;
    id?: unknown;
    trans?: Array<{ to: number; in?: string; out?: string; weight?: unknown }>;
}

interface BossMachine {
    state: BossState[];
    defs?: Record<string, unknown>;
    cons?: Record<string, unknown>;
}

interface MarginalCase {
    name: string;
    newick: string;
    params: Record<string, number>;
    leaves: { name: string; sequence: string[] };
    log_z: number;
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
        expect(c.leaves).toBeDefined();
        expect(typeof c.log_z).toBe('number');
        expect(Number.isFinite(c.log_z)).toBe(true);
        // log P(.) ≤ 0 (we're in [0,1] probability space).
        expect(c.log_z).toBeLessThanOrEqual(0);
        expect(c.oracle).toBe('machine-boss');
    });

    // Placeholder: once evolmoves grows a marginal-over-histories
    // log-likelihood routine for the same (tree, params, leaves), wire
    // it in here and assert |log_z_evolmoves - c.log_z| < 1e-5.
    test.todo(
        'evolmoves marginal log Z agrees with boss to 1e-5 (TBD when '
        + 'marginal-over-histories likelihood lands)'
    );
});
