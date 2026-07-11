/**
 * MutSel (mutation–selection) codon model — correctness of the 61-codon Q, the
 * flat-fitness reduction, reversibility, and the plugin wiring
 * (`ts/substmodels/mutsel.ts`).
 *
 * The load-bearing checks:
 *   - REVERSIBILITY `π_i Q_ij = π_j Q_ji` for a general fitness vector (~1e-12),
 *     the property the Felsenstein root-independence + the reversible slides rest on;
 *   - the FLAT-FITNESS reduction: with all fitnesses equal, Q equals an INDEPENDENT
 *     pure-nucleotide-mutation codon matrix (bit-check), and the stationary equals
 *     the mutation composition π^mut ∝ ∏ φ.
 */
import {
    buildMutSelRateMatrix, buildMutSelRateMatrixCodon, codonFitnessFromAA, CODON_AA_INDEX,
    mutSelPrior, fixationTerm, nucFreqsFromCodonEqm,
    AA_ORDER, N_AMINO_ACIDS, N_SENSE_CODONS,
} from '../substmodels/mutsel';
import { STANDARD_CODON_ORDER, STANDARD_GENETIC_CODE, codonAlphabet, tokenizeCodonRow } from '../substmodels/codon';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping } from '../sequence';
import { parseTreeAndMSA } from '../history';
import { computeLogSub } from '../mcmc';
import { chainStateFromHistory } from '../priors';
import { seededRNG } from '../rng';

const ORDER = STANDARD_CODON_ORDER;
const NUC_INDEX: Record<string, number> = { A: 0, C: 1, G: 2, T: 3 };
const idx = (c: string) => {
    const i = ORDER.indexOf(c);
    if (i < 0) throw new Error(`codon ${c} not in sense order`);
    return i;
};
const zeros = () => Array(N_AMINO_ACIDS).fill(0);

function isTransition(a: string, b: string): boolean {
    const purine = (n: string) => n === 'A' || n === 'G';
    const pyrimidine = (n: string) => n === 'C' || n === 'T';
    return (purine(a) && purine(b)) || (pyrimidine(a) && pyrimidine(b));
}

/** An INDEPENDENT pure-nucleotide-mutation codon matrix (no selection): Q_ij =
 *  φ_b·(transition?κ:1) for single-nt neighbours, reversible w.r.t. π^mut ∝ ∏ φ,
 *  unit-rate normalised.  Shares no code with buildMutSelRateMatrix — the
 *  flat-fitness bit-check reference. */
function pureMutationCodonQ(kappa: number, nucFreqs: number[]): DenseRateMatrix {
    const n = N_SENSE_CODONS;
    const nucSum = nucFreqs.reduce((s, f) => s + f, 0);
    const phi = nucFreqs.map(f => f / nucSum);
    const piMut = ORDER.map(c => phi[NUC_INDEX[c[0]]] * phi[NUC_INDEX[c[1]]] * phi[NUC_INDEX[c[2]]]);
    const z = piMut.reduce((s, p) => s + p, 0);
    const pi = piMut.map(p => p / z);
    const Q = new DenseRateMatrix(createDummyAlphabetMapping(codonAlphabet()), pi);
    const rates: number[][] = Array.from({ length: n }, () => Array(n).fill(0));
    for (let i = 0; i < n; i++) {
        for (let j = 0; j < n; j++) {
            if (i === j) continue;
            const ci = ORDER[i], cj = ORDER[j];
            let diff = 0, b = '', a = '';
            for (let p = 0; p < 3; p++) if (ci[p] !== cj[p]) { diff++; a = ci[p]; b = cj[p]; }
            if (diff === 1) rates[i][j] = phi[NUC_INDEX[b]] * (isTransition(a, b) ? kappa : 1);
        }
    }
    let meanRate = 0;
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) if (i !== j) meanRate += pi[i] * rates[i][j];
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
        if (i !== j && rates[i][j] > 0) Q.setRate(i, j, rates[i][j] / meanRate);
    }
    Q.setNegativeDiagonal();
    return Q;
}

describe('fixationTerm', () => {
    test('S(0) = 1 (removable singularity, synonymous neutral)', () => {
        expect(fixationTerm(0)).toBe(1);
    });
    test('the reversibility identity e^{F_i} S(d) = e^{F_j} S(-d), i.e. S(d)/S(-d) = e^d', () => {
        for (const d of [0.3, 1, -0.7, 2.5, -3]) {
            expect(fixationTerm(d) / fixationTerm(-d)).toBeCloseTo(Math.exp(d), 10);
        }
    });
    test('continuous through 0 (matches d/(1-e^{-d}) as d→0)', () => {
        for (const d of [1e-6, -1e-6, 1e-4, 5e-9]) {
            const ref = d === 0 ? 1 : d / (1 - Math.exp(-d));
            expect(fixationTerm(d)).toBeCloseTo(ref, 6);
        }
    });
    test('beneficial d>0 enhances (S>1), deleterious d<0 suppresses (0<S<1)', () => {
        expect(fixationTerm(2)).toBeGreaterThan(1);
        expect(fixationTerm(-2)).toBeGreaterThan(0);
        expect(fixationTerm(-2)).toBeLessThan(1);
    });
});

describe('buildMutSelRateMatrix — structure', () => {
    const uni = [0.25, 0.25, 0.25, 0.25];
    test('is a 61-state matrix', () => {
        expect(buildMutSelRateMatrix(zeros(), 2, uni).getSize()).toBe(61);
    });
    test('rows sum to zero (valid generator) for a general fitness vector', () => {
        const F = AA_ORDER.split('').map((_, k) => Math.sin(k) * 1.5);
        const Q = buildMutSelRateMatrix(F, 2.4, [0.3, 0.2, 0.2, 0.3]).getMatrix();
        for (let i = 0; i < 61; i++) {
            let s = 0;
            for (let j = 0; j < 61; j++) s += Q.get([i, j]) as number;
            expect(Math.abs(s)).toBeLessThan(1e-12);
        }
    });
    test('REVERSIBLE: π_i Q_ij == π_j Q_ji (detailed balance) for a general fitness vector', () => {
        const F = AA_ORDER.split('').map((_, k) => ((k % 5) - 2) * 0.8);   // spread of + and − fitnesses
        const Q = buildMutSelRateMatrix(F, 2.7, [0.32, 0.18, 0.22, 0.28]);
        const pi = Q.getEqmProbs();
        const M = Q.getMatrix();
        for (let i = 0; i < 61; i++) {
            for (let j = i + 1; j < 61; j++) {
                const lhs = pi[i] * (M.get([i, j]) as number);
                const rhs = pi[j] * (M.get([j, i]) as number);
                expect(Math.abs(lhs - rhs)).toBeLessThan(1e-12);
            }
        }
    });
    test('multi-nucleotide changes are instantaneously forbidden', () => {
        const M = buildMutSelRateMatrix(zeros(), 2, uni).getMatrix();
        expect(M.get([idx('TTT'), idx('AAA')]) as number).toBe(0);   // 3 positions differ
        expect(M.get([idx('TTT'), idx('TCC')]) as number).toBe(0);   // 2 positions differ
        expect(M.get([idx('TTT'), idx('TTC')]) as number).toBeGreaterThan(0);  // 1 position
    });
    test('unit-rate normalization: −Σ π_i Q_ii = 1', () => {
        const F = AA_ORDER.split('').map((_, k) => (k % 3) - 1);
        const Q = buildMutSelRateMatrix(F, 2.1, [0.3, 0.2, 0.2, 0.3]);
        const pi = Q.getEqmProbs();
        const M = Q.getMatrix();
        let mean = 0;
        for (let i = 0; i < 61; i++) mean += -pi[i] * (M.get([i, i]) as number);
        expect(mean).toBeCloseTo(1, 10);
    });
    test('rejects wrong-length inputs and negative κ', () => {
        expect(() => buildMutSelRateMatrix([0, 0, 0], 2, uni)).toThrow(/fitness/);
        expect(() => buildMutSelRateMatrix(zeros(), 2, [1, 2, 3])).toThrow(/nucleotide/);
        expect(() => buildMutSelRateMatrix(zeros(), -1, uni)).toThrow(/kappa/);
    });
});

describe('buildMutSelRateMatrix — flat-fitness reduction (the load-bearing pin)', () => {
    for (const [kappa, nuc] of [[2, [0.25, 0.25, 0.25, 0.25]], [3.3, [0.32, 0.18, 0.22, 0.28]]] as [number, number[]][]) {
        test(`flat fitness ⇒ pure nucleotide-mutation codon Q (κ=${kappa})`, () => {
            const mutsel = buildMutSelRateMatrix(zeros(), kappa, nuc).getMatrix();
            const pure = pureMutationCodonQ(kappa, nuc).getMatrix();
            for (let i = 0; i < 61; i++) {
                for (let j = 0; j < 61; j++) {
                    expect(mutsel.get([i, j]) as number).toBeCloseTo(pure.get([i, j]) as number, 12);
                }
            }
        });
        test(`flat fitness ⇒ stationary equals the mutation composition π^mut (κ=${kappa})`, () => {
            const piMutsel = buildMutSelRateMatrix(zeros(), kappa, nuc).getEqmProbs();
            const piPure = pureMutationCodonQ(kappa, nuc).getEqmProbs();
            for (let i = 0; i < 61; i++) expect(piMutsel[i]).toBeCloseTo(piPure[i], 12);
        });
    }
    test('a non-flat fitness vector genuinely differs from the neutral process', () => {
        const uni = [0.25, 0.25, 0.25, 0.25];
        const flat = buildMutSelRateMatrix(zeros(), 2, uni).getMatrix();
        const F = zeros(); F[AA_ORDER.indexOf('K')] = 2;   // Lys strongly preferred
        const sel = buildMutSelRateMatrix(F, 2, uni).getMatrix();
        // Some entry must move (a change INTO a Lys codon is up-weighted).
        let maxDiff = 0;
        for (let i = 0; i < 61; i++) for (let j = 0; j < 61; j++) {
            maxDiff = Math.max(maxDiff, Math.abs((sel.get([i, j]) as number) - (flat.get([i, j]) as number)));
        }
        expect(maxDiff).toBeGreaterThan(1e-3);
    });
});

describe('nucFreqsFromCodonEqm', () => {
    test('uniform codon equilibrium ⇒ uniform nucleotide frequencies', () => {
        const uni = Array(N_SENSE_CODONS).fill(1 / N_SENSE_CODONS);
        const phi = nucFreqsFromCodonEqm(uni);
        expect(phi.reduce((s, x) => s + x, 0)).toBeCloseTo(1, 12);
        // The 61 sense codons are NOT perfectly balanced across nucleotides (stops removed),
        // but each frequency stays within a sensible band around 0.25.
        for (const f of phi) { expect(f).toBeGreaterThan(0.2); expect(f).toBeLessThan(0.3); }
    });
    test('rejects a wrong-length equilibrium', () => {
        expect(() => nucFreqsFromCodonEqm([0.5, 0.5])).toThrow(/codon frequencies/);
    });
});

// A tiny codon history for the wiring tests; internal nodes carry '***' placeholder
// codon rows so the Felsenstein pruning propagates up the tree.
function codonHistory() {
    const newick = '((A:0.3,B:0.3)P:0.2,C:0.4)R;';
    const rows = new Map<string, string>([
        ['A', 'AAAAATGCT'], ['B', 'AAGAACGCC'], ['C', 'AATAAAGCA'],
        ['P', '*********'], ['R', '*********'],
    ]);
    return parseTreeAndMSA(newick, rows, codonAlphabet(), '-', undefined, (r) => tokenizeCodonRow(r)).history;
}

describe('mutSelPrior — plugin wiring', () => {
    test('owns the mutsel.fitness slot (and mutsel.kappa only when sampleKappa)', () => {
        const t1 = mutSelPrior();
        expect(t1.name).toBe('mutsel');
        expect(t1.stateSchema.map(s => s.slotName)).toEqual(['mutsel.fitness']);
        const t2 = mutSelPrior({ sampleKappa: true });
        expect(t2.stateSchema.map(s => s.slotName)).toEqual(['mutsel.fitness', 'mutsel.kappa']);
    });

    test('sampleInitial seeds a length-20 fitness vector with the reference pinned to 0', () => {
        const t = mutSelPrior({ initialFitness: { K: 1.5, A: 9 }, referenceAA: 'A' });
        const m = t.sampleInitial(seededRNG(1), chainStateFromHistory(codonHistory()));
        const F = m.get('mutsel.fitness')!.value as number[];
        expect(F.length).toBe(20);
        expect(F[AA_ORDER.indexOf('K')]).toBe(1.5);
        expect(F[AA_ORDER.indexOf('A')]).toBe(0);   // reference pinned even though initialFitness set it
    });

    test('logProb returns the summed Gaussian prior over the free fitnesses only', () => {
        const t = mutSelPrior({ freeAAs: ['K', 'N'], referenceAA: 'A', fitnessPriorSd: 2 });
        const st = chainStateFromHistory(codonHistory());
        const F = Array(20).fill(0);
        F[AA_ORDER.indexOf('K')] = 1;
        F[AA_ORDER.indexOf('N')] = -0.5;
        st.extra.set('mutsel.fitness', { kind: 'RealArray', value: F });
        const logN = (x: number, sd: number) => -0.5 * Math.log(2 * Math.PI * sd * sd) - (x * x) / (2 * sd * sd);
        expect(t.logProb(st)).toBeCloseTo(logN(1, 2) + logN(-0.5, 2), 12);
    });

    test('substitution override matches computeLogSub with the rebuilt Q', async () => {
        const nuc = [0.3, 0.2, 0.2, 0.3];
        const t = mutSelPrior({ nucFreqs: nuc, initialKappa: 2.4 });
        const h = codonHistory();
        const override = t.likelihoodFactorOverrides!.get('substitution-felsenstein')!;
        const F = Array(20).fill(0);
        F[AA_ORDER.indexOf('K')] = 1.2;
        F[AA_ORDER.indexOf('N')] = -0.4;
        const extra = new Map([['mutsel.fitness', { kind: 'RealArray', value: F }]]);
        const viaOverride = await override(h, {} as any, extra as any);
        const direct = computeLogSub(h, buildMutSelRateMatrix(F, 2.4, nuc, true));
        expect(viaOverride).toBeCloseTo(direct, 12);
    });

    test('override responds to fitness: different fitnesses ⇒ different substitution LL', async () => {
        const t = mutSelPrior();
        const h = codonHistory();
        const override = t.likelihoodFactorOverrides!.get('substitution-felsenstein')!;
        const at = async (fk: number) => {
            const F = Array(20).fill(0); F[AA_ORDER.indexOf('K')] = fk;
            return override(h, {} as any, new Map([['mutsel.fitness', { kind: 'RealArray', value: F }]]) as any);
        };
        expect(Math.abs((await at(-2)) - (await at(2)))).toBeGreaterThan(1e-6);
    });

    test('fitnessSlide is an additive symmetric move (logHR = 0), touches one free AA, leaves reference fixed', () => {
        const t = mutSelPrior({ freeAAs: ['K', 'N'], referenceAA: 'A' });
        const op = t.operators[0];
        expect(op.name).toBe('fitnessSlide');
        const st = chainStateFromHistory(codonHistory());
        st.extra.set('mutsel.fitness', { kind: 'RealArray', value: Array(20).fill(0) });
        const { proposed, logHR } = op.propose(st, seededRNG(7));
        expect(logHR).toBe(0);
        const F = proposed.extra.get('mutsel.fitness')!.value as number[];
        // Exactly one FREE coordinate moved; the reference (A) is untouched.
        const moved = F.map((v, k) => (v !== 0 ? k : -1)).filter(k => k >= 0);
        expect(moved.length).toBe(1);
        expect([AA_ORDER.indexOf('K'), AA_ORDER.indexOf('N')]).toContain(moved[0]);
        expect(F[AA_ORDER.indexOf('A')]).toBe(0);
        // Input state not mutated.
        expect((st.extra.get('mutsel.fitness')!.value as number[]).every(v => v === 0)).toBe(true);
    });

    test('kappaSlide returns the multiplicative Hastings ratio log(κ\'/κ)', () => {
        const t = mutSelPrior({ sampleKappa: true, initialKappa: 2 });
        const op = t.operators.find(o => o.name === 'kappaSlide')!;
        const st = chainStateFromHistory(codonHistory());
        st.extra.set('mutsel.kappa', { kind: 'RealArray', value: [2] });
        const { proposed, logHR } = op.propose(st, seededRNG(42));
        const kNew = (proposed.extra.get('mutsel.kappa')!.value as number[])[0];
        expect(kNew).toBeGreaterThan(0);
        expect(logHR).toBeCloseTo(Math.log(kNew) - Math.log(2), 12);
    });

    test('every codon translates to one of the 20 standard amino acids (fitness map well-defined)', () => {
        for (const c of ORDER) expect(AA_ORDER.indexOf(STANDARD_GENETIC_CODE[c])).toBeGreaterThanOrEqual(0);
    });
});

describe('MutSel codon-level fitness (\\secref{mutsel})', () => {
    const nuc = [0.32, 0.18, 0.22, 0.28];

    test('codon-fitness with synonymous-shared values == AA-fitness Q (bit-identical reduction)', () => {
        // A general per-AA fitness vector; broadcast to the 61 codons ⇒ MUST give the identical Q.
        const aaF = AA_ORDER.split('').map((_, k) => ((k % 7) - 3) * 0.6);
        const codonF = codonFitnessFromAA(aaF);
        // codonFitnessFromAA must reproduce exactly the internal broadcast (synonymous share).
        for (let i = 0; i < N_SENSE_CODONS; i++) expect(codonF[i]).toBe(aaF[CODON_AA_INDEX[i]]);
        const viaAA = buildMutSelRateMatrix(aaF, 2.7, nuc, true).getMatrix();
        const viaCodon = buildMutSelRateMatrixCodon(codonF, 2.7, nuc, true).getMatrix();
        for (let i = 0; i < 61; i++) for (let j = 0; j < 61; j++) {
            expect(viaCodon.get([i, j]) as number).toBe(viaAA.get([i, j]) as number);   // Object.is-exact
        }
    });

    test('codon-level Q is REVERSIBLE (π_iQ_ij=π_jQ_ji) with SYNONYMOUS-DIFFERING fitnesses', () => {
        // A per-codon fitness where synonymous codons genuinely differ (codon-usage selection).
        const codonF = ORDER.map((_, i) => Math.sin(i * 0.7) * 1.2);
        const Q = buildMutSelRateMatrixCodon(codonF, 2.3, nuc);
        const pi = Q.getEqmProbs();
        const M = Q.getMatrix();
        for (let i = 0; i < 61; i++) for (let j = i + 1; j < 61; j++) {
            const lhs = pi[i] * (M.get([i, j]) as number);
            const rhs = pi[j] * (M.get([j, i]) as number);
            expect(Math.abs(lhs - rhs)).toBeLessThan(1e-12);
        }
    });

    test('synonymous codons CAN differ under codon-level fitness (unlike AA-level)', () => {
        // Two synonymous codons for Leucine differ in fitness ⇒ a synonymous change is no longer neutral.
        const codonF = Array(N_SENSE_CODONS).fill(0);
        const cttA = idx('CTT'), cttG = idx('CTC');   // both Leu
        codonF[cttA] = 2;   // one Leu codon strongly preferred
        const M = buildMutSelRateMatrixCodon(codonF, 2, [0.25, 0.25, 0.25, 0.25]).getMatrix();
        // CTC → CTT (synonymous, single-nt) is up-weighted (F rises), CTT → CTC down-weighted.
        expect(M.get([cttG, cttA]) as number).toBeGreaterThan(M.get([cttA, cttG]) as number);
    });

    test('rejects a wrong-length codon fitness vector', () => {
        expect(() => buildMutSelRateMatrixCodon(Array(20).fill(0), 2, nuc)).toThrow(/codon fitnesses/);
    });

    test('mutSelPrior codon mode owns a length-61 fitness vector (60 free), reference pinned', () => {
        const t = mutSelPrior({ fitnessMode: 'codon', nucFreqs: nuc });
        expect(t.stateSchema.map(s => s.slotName)).toEqual(['mutsel.fitness']);
        const m = t.sampleInitial(seededRNG(1), chainStateFromHistory(codonHistory()));
        const F = m.get('mutsel.fitness')!.value as number[];
        expect(F.length).toBe(N_SENSE_CODONS);
        expect(F[0]).toBe(0);   // default reference = first sense codon
    });

    test('codon-mode substitution override matches computeLogSub with the codon-level Q', async () => {
        const t = mutSelPrior({ fitnessMode: 'codon', nucFreqs: nuc, initialKappa: 2.4 });
        const h = codonHistory();
        const override = t.likelihoodFactorOverrides!.get('substitution-felsenstein')!;
        const F = Array(N_SENSE_CODONS).fill(0);
        F[idx('AAA')] = 1.1; F[idx('AAT')] = -0.5;
        const extra = new Map([['mutsel.fitness', { kind: 'RealArray', value: F }]]);
        const viaOverride = await override(h, {} as any, extra as any);
        const direct = computeLogSub(h, buildMutSelRateMatrixCodon(F, 2.4, nuc, true));
        expect(viaOverride).toBeCloseTo(direct, 12);
    });

    test('codon-mode fitness slide touches one free codon, leaves the reference fixed (logHR 0)', () => {
        const t = mutSelPrior({ fitnessMode: 'codon', nucFreqs: nuc });
        const op = t.operators[0];
        expect(op.name).toBe('fitnessSlide');
        const st = chainStateFromHistory(codonHistory());
        st.extra.set('mutsel.fitness', { kind: 'RealArray', value: Array(N_SENSE_CODONS).fill(0) });
        const { proposed, logHR } = op.propose(st, seededRNG(11));
        expect(logHR).toBe(0);
        const F = proposed.extra.get('mutsel.fitness')!.value as number[];
        const moved = F.map((v, k) => (v !== 0 ? k : -1)).filter(k => k >= 0);
        expect(moved.length).toBe(1);
        expect(moved[0]).not.toBe(0);   // reference (codon 0) untouched
    });
});
