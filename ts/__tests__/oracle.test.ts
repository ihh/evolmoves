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
import { TKF92CondPairHMM, TKF92Params, CondPairStateIndex } from '../tkf';
import { Integer } from '../mathutil';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import {
    unaryMarginal2LeafLogZ,
    marginal2LeafLogZ,
    tkf91RootLengthDist, tkf92RootLengthDist,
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
    leaf_alphabet: 'unary' | 'binary' | 'dna';
    seq_A?: string;
    seq_B?: string;
    leaf_seq_template?: string;
    log_z: number;
    log_z_exact?: number;
    log_z_exact_oracle?: string;
    per_alignment: Array<{ alignment: string[]; log_p: number }>;
    oracle: string;
    oracle_version: string;
    boss_command: string;
}

const ALPHABETS: Record<string, Alphabet> = {
    unary:  ['X'],
    binary: ['0', '1'],
    dna:    ['A', 'C', 'G', 'T'],
};

/**
 * Build TKF92Params with a JC-style rate matrix matching boss's
 * `--tkf92-{root,branch}-{unary,binary,dna}-jc` (or unary-id) presets.
 *
 * Boss convention: pSame(t) = 1/k + (1-1/k)·exp(-t),
 *                  pDiff(t) = (1 - exp(-t)) / k.
 * This corresponds to Q with off-diagonal 1/k and diagonal -(k-1)/k
 * (eigenvalues 0 and -1, exit rate per site = (k-1)/k).
 *
 * For unary (k=1) the rate matrix is [[0]] and exp(Qt) = [[1]],
 * giving an identity substitution as boss's `--unary-id` indicates.
 */
function paramsForAlphabet(
    alphabetName: 'unary' | 'binary' | 'dna',
    lambda: number, mu: number, r: number,
): TKF92Params {
    const alph = ALPHABETS[alphabetName];
    const k = alph.length;
    const mapping = createDummyAlphabetMapping(alph);
    const eqm = new Array(k).fill(1 / k);
    const Q = new DenseRateMatrix(mapping, eqm);
    if (k > 1) {
        const off = 1 / k;
        for (let i = 0; i < k; i++) {
            for (let j = 0; j < k; j++) {
                if (i !== j) Q.setRate(i, j, off);
            }
        }
        Q.setNegativeDiagonal();
    }
    return { sub: Q, indel: { lambda, mu, r } };
}

const RESIDUE_INDEX: Record<string, Record<string, number>> = {
    unary:  { 'X': 0 },
    binary: { '0': 0, '1': 1 },
    dna:    { 'A': 0, 'C': 1, 'G': 2, 'T': 3 },
};

function seqToIndices(
    s: string, alphabet: 'unary' | 'binary' | 'dna',
): number[] {
    const tab = RESIDUE_INDEX[alphabet];
    return Array.from(s).map(ch => {
        const v = tab[ch];
        if (v === undefined) {
            throw new Error(`unknown residue '${ch}' for alphabet '${alphabet}'`);
        }
        return v;
    });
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
    test('evolmoves root machine has the expected 3-state start/insert/end shape', () => {
        const m = readMachine('root_unary_id.json');
        // The evolmoves-root preset is a 3-state singlet: start -> insert
        // (geometric extension self-loop) -> end.  The earlier TKF92-root
        // preset collapsed start into a 2-state emit/stop form; the
        // 3-state form makes the start->insert transition explicit so
        // it can be divided out cleanly.
        expect(m.state).toHaveLength(3);
        expect(m.state[0].id).toBe('start');
        expect(m.state[1].id).toBe('insert');
        expect(m.state[2].id).toBe('end');
        // The insert state self-loops AND can transition to end.
        const s1Targets = (m.state[1].trans ?? []).map(t => t.to).sort();
        expect(s1Targets).toEqual([1, 2]);
    });

    test('tkf92 branch transducer has the canonical 6-state begin/match/hold/insert/delete/end shape', () => {
        const m = readMachine('branch_unary_id.json');
        expect(m.state).toHaveLength(6);
        const ids = m.state.map(s => String(s.id));
        expect(ids).toEqual(['begin', 'match', 'hold', 'insert', 'delete', 'end']);

        // Each non-end state has exactly 4 outgoing transitions (the
        // J/I structural zeros mean S→I, M→J, J→I, I→J, D→J are all
        // absent — leaving 4 non-zero exits per row), all routing to
        // the appropriate subset of {match, hold, insert, delete, end}.
        for (let i = 0; i < 5; i++) {
            const trans = m.state[i].trans ?? [];
            expect(trans).toHaveLength(4);
        }
        expect(m.state[5].trans ?? []).toEqual([]);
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

            // Boss machine state layout: 0=Sta, 1=Mat, 2=Hld(J), 3=Ins,
            // 4=Del, 5=Fin.  evolmoves CondPairStateIndex post-renumber:
            // S=0, M=1, I=2, D=3, E=4, J=5 — so we explicitly map boss
            // state indices to the evolmoves enum below.
            const evol = new TKF92CondPairHMM(
                unaryParams(insRate, delRate, r), t,
            );
            const T = evol.getTransitionMatrix();
            const bossToEvol: Integer[] = [
                CondPairStateIndex.CondPairStateS,  // 0 Sta
                CondPairStateIndex.CondPairStateM,  // 1 Mat
                CondPairStateIndex.CondPairStateJ,  // 2 Hld
                CondPairStateIndex.CondPairStateI,  // 3 Ins
                CondPairStateIndex.CondPairStateD,  // 4 Del
                CondPairStateIndex.CondPairStateE,  // 5 Fin
            ];

            for (const s of machine.state) {
                if (!s.trans) continue;
                for (const tr of s.trans) {
                    const bossW = evalBoss(tr.weight as BossExpr, ctx);
                    const evolW = T[bossToEvol[s.n]][bossToEvol[tr.to]];
                    expect(evolW).toBeCloseTo(bossW, 12);
                }
            }
        },
    );
});

describe('oracle fixtures (numerical cases)', () => {
    const caseDir = path.join(FIXTURE_ROOT, 'cases');
    // Restrict to 2-leaf cases — 3-leaf cases live under
    // `marginal_3leaf_*.json` and are exercised by the multi-leaf
    // constrained-DP test, not by the 2-leaf marginal-log-Z oracle.
    const files = fs.existsSync(caseDir)
        ? fs.readdirSync(caseDir)
            .filter(f => f.endsWith('.json') && !f.startsWith('marginal_3leaf_'))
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
        // Either a Boss --loglike bake (older fixtures) or the in-tree
        // exact-LSE Python phylo-ref (newer bakes).  Both are
        // independent forwards over the boss-emitted phylo machine.
        expect(c.oracle).toMatch(/^(machine-boss|evolmoves-phylo-ref)$/);
    });

    // Felsenstein-over-alignments marginal: for a 2-leaf tree the
    // marginal P(seq_A, seq_B | tree, params) is the explicit sum
    // over root length k of P_root(k) * F_A(k, |seq_A|; t_A)
    //                            * F_B(k, |seq_B|; t_B),
    // where F_X is the 6-state conditional pair HMM Forward likelihood
    // for a length-k unary ancestor and length-|seq_X| descendant.
    // Boss's `--tkf92-root-*` preset uses the zero-inflated κ/ν
    // geometric singlet (LaTeX `\rootlengthprob`), so the test plumbs
    // `tkf92RootLengthDist` to match.
    test.each(files)(
        'evolmoves marginal log Z matches boss for %s',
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
            const params = paramsForAlphabet(c.leaf_alphabet, lambda, mu, r);
            const rootDist = tkf92RootLengthDist(lambda, mu, r);

            let logZ: number;
            if (c.leaf_alphabet === 'unary') {
                // Bump kMax for cases with κ or ν close to 1 (heavy
                // root tails); 200 is plenty even for r ≈ 0.99.
                logZ = unaryMarginal2LeafLogZ(
                    params, tA, tB,
                    c.leaf_lengths.A, c.leaf_lengths.B,
                    rootDist, 200,
                );
            } else {
                const seqA = seqToIndices(c.seq_A!, c.leaf_alphabet);
                const seqB = seqToIndices(c.seq_B!, c.leaf_alphabet);
                const k = ALPHABETS[c.leaf_alphabet].length;
                const eqm = new Array(k).fill(1 / k);
                // For non-unary, kMax is bounded more tightly because
                // root enumeration is σ^kMax; default lenA+lenB+30 is
                // already huge for σ=4.  Use a scaled cap.
                const kMax = c.leaf_alphabet === 'dna'
                    ? c.leaf_lengths.A + c.leaf_lengths.B + 6
                    : c.leaf_lengths.A + c.leaf_lengths.B + 12;
                logZ = marginal2LeafLogZ(
                    params, tA, tB, seqA, seqB, eqm, rootDist, kMax,
                );
            }
            // Compare against the exact-LSE Rust-codegen oracle
            // (`log_z_exact`) when available — a much tighter floor
            // than the original `log_z` from `boss --loglike`'s
            // lookup-table LSE.  Fixtures baked before the codegen
            // landing fall back to `log_z` at 4-decimal tolerance.
            if (c.log_z_exact !== undefined) {
                // Floor: floating-point summation-order noise between
                // evolmoves' Felsenstein-over-alignments TS Forward
                // (explicit sum over root length × per-branch
                // conditional pair HMM Forwards) and the codegen's
                // Rust Forward (boss-composed phylo HMM, exact LSE).
                // Both compute the same algebraic quantity in
                // different orders.  Worst observed gap is ~1.3e-8
                // (DNA, |seq|=4); 7 decimals (5e-8) holds.
                expect(logZ).toBeCloseTo(c.log_z_exact, 7);
            } else {
                expect(logZ).toBeCloseTo(c.log_z, 4);
            }
        },
        30000,
    );
});
