/**
 * Tests for distance measures and MCMC diagnostics.
 */
import {
    robinsonFouldsDistance,
    alignmentDistance,
    branchLengthDistance,
    ancestralAccuracy,
    autocorrelation,
    effectiveSampleSize,
    rHat
} from '../diagnostics';
import { parseTreeAndMSA } from '../history';
import { Tree, makeBranchKey, parseBranch } from '../tree';
import { Alphabet } from '../sequence';

const dnaAlphabet: Alphabet = ['A', 'C', 'G', 'T'];

// --- Distance measures ---

describe('Robinson-Foulds distance', () => {
    it('returns 0 for identical topologies', () => {
        const h = parseTreeAndMSA(
            '((a:1,b:1)e:1,(c:1,d:1)f:1)r;',
            new Map([
                ['a', 'A-'], ['b', 'A-'], ['c', '-A'], ['d', '-A'],
                ['e', '*-'], ['f', '-*'], ['r', '**'],
            ]),
            dnaAlphabet
        ).history;
        const root = h.nodeName.nameToNode.get('r')!;
        const names = h.nodeName.nodeToName;
        expect(robinsonFouldsDistance(h.tree, root, names, h.tree, root, names)).toBe(0);
    });

    it('detects topological differences', () => {
        // Tree 1: ((a,b),(c,d))
        const h1 = parseTreeAndMSA(
            '((a:1,b:1)e:1,(c:1,d:1)f:1)r;',
            new Map([
                ['a', 'A-'], ['b', 'A-'], ['c', '-A'], ['d', '-A'],
                ['e', '*-'], ['f', '-*'], ['r', '**'],
            ]),
            dnaAlphabet
        ).history;
        // Tree 2: ((a,c),(b,d))
        const h2 = parseTreeAndMSA(
            '((a:1,c:1)e:1,(b:1,d:1)f:1)r;',
            new Map([
                ['a', 'A-'], ['c', 'A-'], ['b', '-A'], ['d', '-A'],
                ['e', '*-'], ['f', '-*'], ['r', '**'],
            ]),
            dnaAlphabet
        ).history;
        const r1 = h1.nodeName.nameToNode.get('r')!;
        const r2 = h2.nodeName.nameToNode.get('r')!;
        const dist = robinsonFouldsDistance(
            h1.tree, r1, h1.nodeName.nodeToName,
            h2.tree, r2, h2.nodeName.nodeToName
        );
        expect(dist).toBeGreaterThan(0);
    });

    it('returns 0 for a trivial 2-leaf tree', () => {
        const h = parseTreeAndMSA(
            '(a:1,b:1)r;',
            new Map([['a', 'A'], ['b', 'A'], ['r', '*']]),
            dnaAlphabet
        ).history;
        const root = h.nodeName.nameToNode.get('r')!;
        const names = h.nodeName.nodeToName;
        expect(robinsonFouldsDistance(h.tree, root, names, h.tree, root, names)).toBe(0);
    });
});

describe('Alignment distance', () => {
    it('returns 0 for identical histories', () => {
        const h = parseTreeAndMSA(
            '(a:1,b:1)r;',
            new Map([['a', 'AC'], ['b', 'AC'], ['r', '**']]),
            dnaAlphabet
        ).history;
        expect(alignmentDistance(h, h)).toBe(0);
    });

    it('returns positive distance for different alignments', () => {
        const h1 = parseTreeAndMSA(
            '(a:1,b:1)r;',
            new Map([['a', 'AC'], ['b', 'AC'], ['r', '**']]),
            dnaAlphabet
        ).history;
        const h2 = parseTreeAndMSA(
            '(a:1,b:1)r;',
            new Map([['a', 'AC-'], ['b', '-AC'], ['r', '***']]),
            dnaAlphabet
        ).history;
        expect(alignmentDistance(h1, h2)).toBeGreaterThan(0);
    });
});

describe('Branch length distance', () => {
    it('returns 0 for identical histories', () => {
        const h = parseTreeAndMSA(
            '(a:1,b:1)r;',
            new Map([['a', 'A'], ['b', 'A'], ['r', '*']]),
            dnaAlphabet
        ).history;
        expect(branchLengthDistance(h, h)).toBe(0);
    });

    it('returns correct L2 distance', () => {
        const h1 = parseTreeAndMSA(
            '(a:1,b:1)r;',
            new Map([['a', 'A'], ['b', 'A'], ['r', '*']]),
            dnaAlphabet
        ).history;
        const h2 = parseTreeAndMSA(
            '(a:2,b:2)r;',
            new Map([['a', 'A'], ['b', 'A'], ['r', '*']]),
            dnaAlphabet
        ).history;
        const dist = branchLengthDistance(h1, h2);
        // Two branches each differ by 1, so sqrt(1^2 + 1^2) = sqrt(2)
        expect(dist).toBeCloseTo(Math.sqrt(2), 5);
    });
});

describe('Ancestral accuracy', () => {
    it('returns 1 for identical histories', () => {
        const h = parseTreeAndMSA(
            '((a:1,b:1)e:1,c:1)r;',
            new Map([
                ['a', 'AC'], ['b', 'AC'], ['c', 'AC'],
                ['e', '**'], ['r', '**'],
            ]),
            dnaAlphabet
        ).history;
        expect(ancestralAccuracy(h, h)).toBe(1);
    });
});

// --- MCMC diagnostics ---

describe('Autocorrelation', () => {
    it('returns 1 at lag 0', () => {
        const samples = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        const acf = autocorrelation(samples);
        expect(acf[0]).toBeCloseTo(1, 10);
    });

    it('returns all 1s for constant samples', () => {
        const acf = autocorrelation([5, 5, 5, 5, 5]);
        expect(acf.every(v => v === 1)).toBe(true);
    });

    it('computes correct values for a known series', () => {
        // Alternating series: high negative autocorrelation at lag 1
        const samples = [1, -1, 1, -1, 1, -1, 1, -1, 1, -1];
        const acf = autocorrelation(samples, 2);
        expect(acf[0]).toBeCloseTo(1, 5);
        expect(acf[1]).toBeLessThan(0); // Should be negative
    });

    it('respects maxLag parameter', () => {
        const samples = Array.from({ length: 100 }, (_, i) => Math.sin(i));
        const acf = autocorrelation(samples, 5);
        expect(acf.length).toBe(6); // lags 0..5
    });
});

describe('Effective sample size', () => {
    it('returns n for independent samples', () => {
        // Create pseudo-independent samples using a deterministic formula
        const n = 1000;
        const samples: number[] = [];
        let x = 0.1;
        for (let i = 0; i < n; i++) {
            x = (x * 1103515245 + 12345) % (1 << 30);
            samples.push(x / (1 << 30));
        }
        const ess = effectiveSampleSize(samples);
        // ESS should be close to n for independent samples
        expect(ess).toBeGreaterThan(n * 0.5);
    });

    it('returns low ESS for highly correlated samples', () => {
        // Random walk: highly autocorrelated
        const n = 1000;
        const samples: number[] = [0];
        let x = 0.5;
        for (let i = 1; i < n; i++) {
            x = (x * 1103515245 + 12345) % (1 << 30);
            samples.push(samples[i - 1] + (x / (1 << 30) - 0.5) * 0.01);
        }
        const ess = effectiveSampleSize(samples);
        // ESS should be much less than n for correlated samples
        expect(ess).toBeLessThan(n * 0.5);
    });

    it('returns at least 1', () => {
        expect(effectiveSampleSize([1, 1, 1])).toBeGreaterThanOrEqual(1);
    });
});

describe('R-hat', () => {
    it('returns ~1 for converged chains', () => {
        // Multiple chains sampling from the same distribution
        const chains: number[][] = [];
        for (let c = 0; c < 4; c++) {
            const chain: number[] = [];
            let x = c * 0.1 + 0.5; // Different starting points
            for (let i = 0; i < 500; i++) {
                x = (x * 1103515245 + 12345 + c * 7) % (1 << 30);
                chain.push(x / (1 << 30));
            }
            chains.push(chain);
        }
        const rhat = rHat(chains);
        expect(rhat).toBeCloseTo(1, 0); // Should be near 1
    });

    it('returns > 1 for non-converged chains', () => {
        // Chains with very different means (not mixed)
        const chains = [
            Array(100).fill(0).map((_, i) => i * 0.01),        // Trend up from 0
            Array(100).fill(0).map((_, i) => 100 + i * 0.01),  // Trend up from 100
        ];
        const rhat = rHat(chains);
        expect(rhat).toBeGreaterThan(1.1);
    });

    it('returns NaN for a single chain', () => {
        expect(rHat([[1, 2, 3]])).toBeNaN();
    });
});
