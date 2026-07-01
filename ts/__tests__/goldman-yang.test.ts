/**
 * Goldman–Yang (1994) codon Ka/Ks plugin — correctness of the codon Q, the
 * ω/κ priors, and the F5.5 plugin wiring (`ts/substmodels/goldman-yang.ts`).
 *
 * The rate-matrix tests use uniform codon frequencies with `normalize=false`
 * where clean arithmetic helps (so a single-change rate is π_j·s exactly), and
 * `normalize=true` for the unit-rate assertion.
 */
import {
    buildGY94RateMatrix, goldmanYangKaKsPrior, logGammaDensity, N_SENSE_CODONS,
} from '../substmodels/goldman-yang';
import { STANDARD_CODON_ORDER, STANDARD_GENETIC_CODE, codonAlphabet, tokenizeCodonRow } from '../substmodels/codon';
import { parseTreeAndMSA } from '../history';
import { computeLogSub } from '../mcmc';
import { chainStateFromHistory } from '../priors';
import { seededRNG } from '../rng';

const ORDER = STANDARD_CODON_ORDER;
const idx = (c: string) => {
    const i = ORDER.indexOf(c);
    if (i < 0) throw new Error(`codon ${c} not in sense order`);
    return i;
};
const uniform = () => Array(N_SENSE_CODONS).fill(1 / N_SENSE_CODONS);

describe('buildGY94RateMatrix — structure', () => {
    test('is a 61-state matrix', () => {
        const Q = buildGY94RateMatrix(0.5, 2, uniform());
        expect(Q.getSize()).toBe(61);
    });

    test('rows sum to zero (valid generator)', () => {
        const Q = buildGY94RateMatrix(0.37, 3.1, uniform());
        const M = Q.getMatrix();
        for (let i = 0; i < 61; i++) {
            let s = 0;
            for (let j = 0; j < 61; j++) s += M.get([i, j]) as number;
            expect(Math.abs(s)).toBeLessThan(1e-12);
        }
    });

    test('is reversible: π_i Q_ij == π_j Q_ji (detailed balance)', () => {
        // Non-uniform frequencies to make the test bite.
        const freqs = ORDER.map((_, i) => 1 + (i % 7));  // arbitrary positive, unnormalised
        const Q = buildGY94RateMatrix(0.6, 2.5, freqs);
        const pi = Q.getEqmProbs();
        const M = Q.getMatrix();
        for (let i = 0; i < 61; i++) {
            for (let j = i + 1; j < 61; j++) {
                const lhs = pi[i] * (M.get([i, j]) as number);
                const rhs = pi[j] * (M.get([j, i]) as number);
                expect(Math.abs(lhs - rhs)).toBeLessThan(1e-14);
            }
        }
    });

    test('multi-nucleotide changes are instantaneously forbidden (Q_ij = 0)', () => {
        const Q = buildGY94RateMatrix(0.5, 2, uniform());
        const M = Q.getMatrix();
        // TTT vs AAA differ at all 3 positions; TTT vs TCC at 2.
        expect(M.get([idx('TTT'), idx('AAA')]) as number).toBe(0);
        expect(M.get([idx('TTT'), idx('TCC')]) as number).toBe(0);
        // A single-change neighbour is non-zero (TTT→TTC, pos 3).
        expect(M.get([idx('TTT'), idx('TTC')]) as number).toBeGreaterThan(0);
    });

    test('κ scales transitions but not transversions', () => {
        // TTT→TTC: pos-3 T→C, a transition (both pyrimidines).
        // TTT→TTA: pos-3 T→A, a transversion.
        const q1 = buildGY94RateMatrix(1, 1, uniform(), false).getMatrix();
        const q2 = buildGY94RateMatrix(1, 2, uniform(), false).getMatrix();
        const tsRatio = (q2.get([idx('TTT'), idx('TTC')]) as number) / (q1.get([idx('TTT'), idx('TTC')]) as number);
        const tvRatio = (q2.get([idx('TTT'), idx('TTA')]) as number) / (q1.get([idx('TTT'), idx('TTA')]) as number);
        expect(tsRatio).toBeCloseTo(2, 10);   // κ doubled ⇒ transition rate doubles
        expect(tvRatio).toBeCloseTo(1, 10);   // transversion unaffected
    });

    test('ω scales non-synonymous but not synonymous changes', () => {
        // TTT(Phe)→TTC(Phe): synonymous.  TTT(Phe)→TTA(Leu): non-synonymous.
        expect(STANDARD_GENETIC_CODE['TTT']).toBe(STANDARD_GENETIC_CODE['TTC']);
        expect(STANDARD_GENETIC_CODE['TTT']).not.toBe(STANDARD_GENETIC_CODE['TTA']);
        const q1 = buildGY94RateMatrix(1.0, 2, uniform(), false).getMatrix();
        const qh = buildGY94RateMatrix(0.5, 2, uniform(), false).getMatrix();
        const synRatio = (qh.get([idx('TTT'), idx('TTC')]) as number) / (q1.get([idx('TTT'), idx('TTC')]) as number);
        const nonRatio = (qh.get([idx('TTT'), idx('TTA')]) as number) / (q1.get([idx('TTT'), idx('TTA')]) as number);
        expect(synRatio).toBeCloseTo(1, 10);   // synonymous unaffected by ω
        expect(nonRatio).toBeCloseTo(0.5, 10); // ω halved ⇒ non-syn rate halves
    });

    test('unit-rate normalization: −Σ π_i Q_ii = 1', () => {
        const freqs = ORDER.map((_, i) => 1 + ((i * 3) % 11));
        const Q = buildGY94RateMatrix(0.4, 2.7, freqs, true);
        const pi = Q.getEqmProbs();
        const M = Q.getMatrix();
        let meanRate = 0;
        for (let i = 0; i < 61; i++) meanRate += -pi[i] * (M.get([i, i]) as number);
        expect(meanRate).toBeCloseTo(1, 10);
    });

    test('ω=1,κ=1,uniform π, normalize=false: every single-change rate is 1/61', () => {
        const M = buildGY94RateMatrix(1, 1, uniform(), false).getMatrix();
        // All single-nucleotide neighbours have identical rate π_j = 1/61.
        expect(M.get([idx('TTT'), idx('TTC')]) as number).toBeCloseTo(1 / 61, 12); // syn transition
        expect(M.get([idx('TTT'), idx('TTA')]) as number).toBeCloseTo(1 / 61, 12); // nonsyn transversion
        expect(M.get([idx('AAA'), idx('AAG')]) as number).toBeCloseTo(1 / 61, 12); // syn transition
    });

    test('rejects wrong-length frequencies and negative parameters', () => {
        expect(() => buildGY94RateMatrix(0.5, 2, [1, 2, 3])).toThrow(/frequencies/);
        expect(() => buildGY94RateMatrix(-1, 2, uniform())).toThrow(/omega and kappa/);
        expect(() => buildGY94RateMatrix(0.5, -2, uniform())).toThrow(/omega and kappa/);
    });
});

describe('logGammaDensity', () => {
    test('Exponential(1) = Gamma(1,1): log p(x) = -x', () => {
        for (const x of [0.1, 0.5, 1, 2, 5]) {
            expect(logGammaDensity(x, { shape: 1, rate: 1 })).toBeCloseTo(-x, 12);
        }
    });

    test('integrates to 1 over a fine grid (proper normalisation)', () => {
        const p = { shape: 2, rate: 1.5 };
        const dx = 0.001, xmax = 40;
        let mass = 0;
        for (let x = dx / 2; x < xmax; x += dx) mass += Math.exp(logGammaDensity(x, p)) * dx;
        expect(mass).toBeCloseTo(1, 3);
    });

    test('returns -Infinity at non-positive support', () => {
        expect(logGammaDensity(0, { shape: 1, rate: 1 })).toBe(-Infinity);
        expect(logGammaDensity(-0.5, { shape: 2, rate: 1 })).toBe(-Infinity);
    });
});

// A tiny codon history shared by the wiring tests.  Internal nodes P and R carry
// the '***'-per-column placeholder codon rows so they are PRESENT-but-unobserved in
// every column (the Felsenstein pruning needs internal nodes present to propagate up
// the tree; a leaf-only alignment leaves ancestors absent and the substitution
// likelihood collapses to the equilibrium-only Σ log π).
function codonHistory() {
    const newick = '((A:0.3,B:0.3)P:0.2,C:0.4)R;';
    const rows = new Map<string, string>([
        ['A', 'TTTAAAGGG'], ['B', 'TTCAAAGGG'], ['C', 'TTGAATGGG'],
        ['P', '*********'], ['R', '*********'],   // 3 placeholder codons each
    ]);
    return parseTreeAndMSA(newick, rows, codonAlphabet(), '-', undefined, (r) => tokenizeCodonRow(r)).history;
}

describe('goldmanYangKaKsPrior — plugin wiring', () => {
    test('owns the codon.omega slot (and codon.kappa only when sampleKappa)', () => {
        const t1 = goldmanYangKaKsPrior();
        expect(t1.name).toBe('goldman-yang-kaks');
        expect(t1.stateSchema.map(s => s.slotName)).toEqual(['codon.omega']);
        const t2 = goldmanYangKaKsPrior({ sampleKappa: true });
        expect(t2.stateSchema.map(s => s.slotName)).toEqual(['codon.omega', 'codon.kappa']);
    });

    test('sampleInitial seeds the owned slots', () => {
        const t = goldmanYangKaKsPrior({ initialOmega: 0.7, initialKappa: 3, sampleKappa: true });
        const m = t.sampleInitial(seededRNG(1), chainStateFromHistory(codonHistory()));
        expect((m.get('codon.omega')!.value as number[])[0]).toBe(0.7);
        expect((m.get('codon.kappa')!.value as number[])[0]).toBe(3);
    });

    test('logProb returns the ω (+κ) Gamma prior density', () => {
        const t = goldmanYangKaKsPrior({
            omegaPrior: { shape: 1, rate: 1 }, kappaPrior: { shape: 2, rate: 1 }, sampleKappa: true,
        });
        const st = chainStateFromHistory(codonHistory());
        st.extra.set('codon.omega', { kind: 'RealArray', value: [0.5] });
        st.extra.set('codon.kappa', { kind: 'RealArray', value: [3] });
        const expected = logGammaDensity(0.5, { shape: 1, rate: 1 }) + logGammaDensity(3, { shape: 2, rate: 1 });
        expect(t.logProb(st)).toBeCloseTo(expected, 12);
    });

    test('substitution override matches computeLogSub with the rebuilt Q', async () => {
        const t = goldmanYangKaKsPrior();
        const h = codonHistory();
        const override = t.likelihoodFactorOverrides!.get('substitution-felsenstein')!;
        const extra = new Map([
            ['codon.omega', { kind: 'RealArray', value: [0.33] }],
            ['codon.kappa', { kind: 'RealArray', value: [2.4] }],
        ]);
        const viaOverride = await override(h, {} as any, extra as any);
        const Q = buildGY94RateMatrix(0.33, 2.4, uniform(), true);
        const direct = computeLogSub(h, Q);
        expect(viaOverride).toBeCloseTo(direct, 12);
    });

    test('override responds to ω: a different ω yields a different substitution LL', async () => {
        const t = goldmanYangKaKsPrior();
        const h = codonHistory();
        const override = t.likelihoodFactorOverrides!.get('substitution-felsenstein')!;
        const at = async (w: number) => override(h, {} as any,
            new Map([['codon.omega', { kind: 'RealArray', value: [w] }]]) as any);
        expect(Math.abs((await at(0.2)) - (await at(1.5)))).toBeGreaterThan(1e-6);
    });

    test('ω slide operator returns the multiplicative-proposal Hastings ratio log(ω\'/ω)', () => {
        const t = goldmanYangKaKsPrior({ initialOmega: 0.5 });
        const op = t.operators[0];
        expect(op.name).toBe('omegaSlide');
        const st = chainStateFromHistory(codonHistory());
        st.extra.set('codon.omega', { kind: 'RealArray', value: [0.5] });
        const { proposed, logHR } = op.propose(st, seededRNG(42));
        const wOld = 0.5;
        const wNew = (proposed.extra.get('codon.omega')!.value as number[])[0];
        expect(wNew).toBeGreaterThan(0);
        expect(wNew).not.toBe(wOld);
        expect(logHR).toBeCloseTo(Math.log(wNew) - Math.log(wOld), 12);
        // The proposal must not mutate the input state's slot.
        expect((st.extra.get('codon.omega')!.value as number[])[0]).toBe(0.5);
    });
});
