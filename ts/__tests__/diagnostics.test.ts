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
    rHat,
    historySplits,
    splitFrequencies,
    averageStdDevSplitFrequencies,
    treeHeight,
    totalTreeLength,
    totalAlignmentLength,
    perParameterESS,
    topologyTraceESS,
    topologyTraceESSGuarded,
    distinctTopologyCount,
    distinctAlignmentCount,
    alignmentTraceESS,
    mixedTraceESS,
    windowedStructureESS,
} from '../diagnostics';
import { parseTreeAndMSA, History } from '../history';
import { Tree, makeBranchKey, parseBranch } from '../tree';
import { Alphabet } from '../sequence';

const dnaAlphabet: Alphabet = ['A', 'C', 'G', 'T'];

// --- Distance measures ---

describe('Robinson-Foulds distance', () => {
    it('returns 0 for identical topologies', async () => {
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

    it('detects topological differences', async () => {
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

    it('returns 0 for a trivial 2-leaf tree', async () => {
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
    it('returns 0 for identical histories', async () => {
        const h = parseTreeAndMSA(
            '(a:1,b:1)r;',
            new Map([['a', 'AC'], ['b', 'AC'], ['r', '**']]),
            dnaAlphabet
        ).history;
        expect(alignmentDistance(h, h)).toBe(0);
    });

    it('returns positive distance for different alignments', async () => {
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
    it('returns 0 for identical histories', async () => {
        const h = parseTreeAndMSA(
            '(a:1,b:1)r;',
            new Map([['a', 'A'], ['b', 'A'], ['r', '*']]),
            dnaAlphabet
        ).history;
        expect(branchLengthDistance(h, h)).toBe(0);
    });

    it('returns correct L2 distance', async () => {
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
    it('returns 1 for identical histories', async () => {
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
    it('returns 1 at lag 0', async () => {
        const samples = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        const acf = autocorrelation(samples);
        expect(acf[0]).toBeCloseTo(1, 10);
    });

    it('returns all 1s for constant samples', async () => {
        const acf = autocorrelation([5, 5, 5, 5, 5]);
        expect(acf.every(v => v === 1)).toBe(true);
    });

    it('computes correct values for a known series', async () => {
        // Alternating series: high negative autocorrelation at lag 1
        const samples = [1, -1, 1, -1, 1, -1, 1, -1, 1, -1];
        const acf = autocorrelation(samples, 2);
        expect(acf[0]).toBeCloseTo(1, 5);
        expect(acf[1]).toBeLessThan(0); // Should be negative
    });

    it('respects maxLag parameter', async () => {
        const samples = Array.from({ length: 100 }, (_, i) => Math.sin(i));
        const acf = autocorrelation(samples, 5);
        expect(acf.length).toBe(6); // lags 0..5
    });
});

describe('Effective sample size', () => {
    it('returns n for independent samples', async () => {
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

    it('returns low ESS for highly correlated samples', async () => {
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

    it('returns at least 1', async () => {
        expect(effectiveSampleSize([1, 1, 1])).toBeGreaterThanOrEqual(1);
    });
});

describe('R-hat', () => {
    it('returns ~1 for converged chains', async () => {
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

    it('returns > 1 for non-converged chains', async () => {
        // Chains with very different means (not mixed)
        const chains = [
            Array(100).fill(0).map((_, i) => i * 0.01),        // Trend up from 0
            Array(100).fill(0).map((_, i) => 100 + i * 0.01),  // Trend up from 100
        ];
        const rhat = rHat(chains);
        expect(rhat).toBeGreaterThan(1.1);
    });

    it('returns NaN for a single chain', async () => {
        expect(rHat([[1, 2, 3]])).toBeNaN();
    });
});

// --- Split-frequency diagnostics ---

describe('historySplits', () => {
    it('extracts bipartitions from a 4-leaf tree', async () => {
        // ((a,b),(c,d)) — includes leaf splits and internal splits a|b, c|d
        const h = parseTreeAndMSA(
            '((a:1,b:1)e:1,(c:1,d:1)f:1)r;',
            new Map([
                ['a', 'A-'], ['b', 'A-'], ['c', '-A'], ['d', '-A'],
                ['e', '*-'], ['f', '-*'], ['r', '**'],
            ]),
            dnaAlphabet
        ).history;
        const splits = historySplits(h);
        // The single non-trivial split of this tree is {a,b}|{c,d}.  It is now
        // stored ONCE in canonical (lex-min) form 'a|b' — not double-counted as
        // both 'a|b' and 'c|d' (the pre-fix rooting-dependent bug).
        expect(splits.has('a|b')).toBe(true);
        expect(splits.has('c|d')).toBe(false);
    });

    it('returns few splits for a 2-leaf tree', async () => {
        const h = parseTreeAndMSA(
            '(a:1,b:1)r;',
            new Map([['a', 'A'], ['b', 'A'], ['r', '*']]),
            dnaAlphabet
        ).history;
        const splits = historySplits(h);
        // 2-leaf tree: leaf bipartitions are trivial (size 1 vs size 1)
        // but both map to the same canonical form, so at most 1 unique split
        expect(splits.size).toBeLessThanOrEqual(2);
    });
});

describe('splitFrequencies', () => {
    it('returns frequency 1 for identical samples', async () => {
        const h = parseTreeAndMSA(
            '((a:1,b:1)e:1,(c:1,d:1)f:1)r;',
            new Map([
                ['a', 'A-'], ['b', 'A-'], ['c', '-A'], ['d', '-A'],
                ['e', '*-'], ['f', '-*'], ['r', '**'],
            ]),
            dnaAlphabet
        ).history;
        const freq = splitFrequencies([h, h, h]);
        for (const f of freq.values()) {
            expect(f).toBe(1);
        }
    });
});

describe('averageStdDevSplitFrequencies', () => {
    it('returns 0 for identical chains', async () => {
        const h = parseTreeAndMSA(
            '((a:1,b:1)e:1,(c:1,d:1)f:1)r;',
            new Map([
                ['a', 'A-'], ['b', 'A-'], ['c', '-A'], ['d', '-A'],
                ['e', '*-'], ['f', '-*'], ['r', '**'],
            ]),
            dnaAlphabet
        ).history;
        const chain = [h, h, h];
        const asdsf = averageStdDevSplitFrequencies([chain, chain]);
        expect(asdsf).toBe(0);
    });

    it('returns NaN for a single chain', async () => {
        const h = parseTreeAndMSA(
            '(a:1,b:1)r;',
            new Map([['a', 'A'], ['b', 'A'], ['r', '*']]),
            dnaAlphabet
        ).history;
        expect(averageStdDevSplitFrequencies([[h]])).toBeNaN();
    });

    it('returns positive value for different topologies', async () => {
        const h1 = parseTreeAndMSA(
            '((a:1,b:1)e:1,(c:1,d:1)f:1)r;',
            new Map([
                ['a', 'A-'], ['b', 'A-'], ['c', '-A'], ['d', '-A'],
                ['e', '*-'], ['f', '-*'], ['r', '**'],
            ]),
            dnaAlphabet
        ).history;
        const h2 = parseTreeAndMSA(
            '((a:1,c:1)e:1,(b:1,d:1)f:1)r;',
            new Map([
                ['a', 'A-'], ['c', 'A-'], ['b', '-A'], ['d', '-A'],
                ['e', '*-'], ['f', '-*'], ['r', '**'],
            ]),
            dnaAlphabet
        ).history;
        const asdsf = averageStdDevSplitFrequencies([[h1, h1], [h2, h2]]);
        expect(asdsf).toBeGreaterThan(0);
    });
});

// --- Per-parameter summary statistics ---

describe('treeHeight', () => {
    it('computes correct height for a simple tree', async () => {
        // (a:2, b:3)r — height is max(2, 3) = 3
        const h = parseTreeAndMSA(
            '(a:2,b:3)r;',
            new Map([['a', 'A'], ['b', 'A'], ['r', '*']]),
            dnaAlphabet
        ).history;
        expect(treeHeight(h)).toBeCloseTo(3, 5);
    });

    it('computes correct height for a deeper tree', async () => {
        // ((a:1,b:1)e:2, c:4)r — paths: a=1+2=3, b=1+2=3, c=4; height=4
        const h = parseTreeAndMSA(
            '((a:1,b:1)e:2,c:4)r;',
            new Map([
                ['a', 'AC'], ['b', 'AC'], ['c', 'AC'],
                ['e', '**'], ['r', '**'],
            ]),
            dnaAlphabet
        ).history;
        expect(treeHeight(h)).toBeCloseTo(4, 5);
    });
});

describe('totalTreeLength', () => {
    it('sums all branch lengths', async () => {
        // (a:1, b:2)r — total = 1 + 2 = 3
        const h = parseTreeAndMSA(
            '(a:1,b:2)r;',
            new Map([['a', 'A'], ['b', 'A'], ['r', '*']]),
            dnaAlphabet
        ).history;
        expect(totalTreeLength(h)).toBeCloseTo(3, 5);
    });
});

describe('totalAlignmentLength', () => {
    it('returns number of MSA columns', async () => {
        // 2 columns
        const h = parseTreeAndMSA(
            '(a:1,b:1)r;',
            new Map([['a', 'AC'], ['b', 'AC'], ['r', '**']]),
            dnaAlphabet
        ).history;
        expect(totalAlignmentLength(h)).toBe(2);
    });

    it('counts gap columns', async () => {
        // 3 columns (with gaps)
        const h = parseTreeAndMSA(
            '(a:1,b:1)r;',
            new Map([['a', 'AC-'], ['b', '-AC'], ['r', '***']]),
            dnaAlphabet
        ).history;
        expect(totalAlignmentLength(h)).toBe(3);
    });
});

describe('perParameterESS', () => {
    it('returns ESS for each parameter', async () => {
        const h = parseTreeAndMSA(
            '(a:1,b:1)r;',
            new Map([['a', 'A'], ['b', 'A'], ['r', '*']]),
            dnaAlphabet
        ).history;
        const ess = perParameterESS([h, h, h, h]);
        expect(ess.has('treeHeight')).toBe(true);
        expect(ess.has('totalTreeLength')).toBe(true);
        expect(ess.has('alignmentLength')).toBe(true);
    });

    it('returns sample count for fewer than 4 samples', async () => {
        const h = parseTreeAndMSA(
            '(a:1,b:1)r;',
            new Map([['a', 'A'], ['b', 'A'], ['r', '*']]),
            dnaAlphabet
        ).history;
        const ess = perParameterESS([h, h]);
        expect(ess.get('treeHeight')).toBe(2);
    });

    it('includes per-branch ESS for common branches', async () => {
        const h = parseTreeAndMSA(
            '(a:1,b:2)r;',
            new Map([['a', 'A'], ['b', 'A'], ['r', '*']]),
            dnaAlphabet
        ).history;
        const ess = perParameterESS([h, h, h, h]);
        const branchKeys = Array.from(ess.keys()).filter(k => k.startsWith('branch_'));
        expect(branchKeys.length).toBeGreaterThan(0);
    });
});

describe('bipartitions: balanced-split canonicalization (rooting-invariance)', () => {
    // Two DIFFERENT rootings of the SAME unrooted 4-leaf tree {a,b}|{c,d}.
    const rootInternal = parseTreeAndMSA(
        '((a:1,b:1)e:1,(c:1,d:1)f:1)g;',
        new Map([['a', 'A'], ['b', 'A'], ['c', 'A'], ['d', 'A'], ['e', '*'], ['f', '*'], ['g', '*']]),
        dnaAlphabet,
    ).history;
    const rootPendant = parseTreeAndMSA(
        '(c:1,(d:1,(a:1,b:1)e:1)f:1)g;',
        new Map([['a', 'A'], ['b', 'A'], ['c', 'A'], ['d', 'A'], ['e', '*'], ['f', '*'], ['g', '*']]),
        dnaAlphabet,
    ).history;

    it('same unrooted tree under different rootings → identical split set + RF 0', () => {
        const s1 = historySplits(rootInternal);
        const s2 = historySplits(rootPendant);
        // The non-trivial balanced split {a,b}|{c,d} must canonicalize identically.
        expect(s1.has('a|b')).toBe(true);
        expect(s2.has('a|b')).toBe(true);
        expect(s1.has('c|d')).toBe(false);   // pre-fix this leaked in for the internal rooting
        const rg = rootInternal.nodeName.nameToNode.get('g')!;
        const rp = rootPendant.nodeName.nameToNode.get('g')!;
        expect(robinsonFouldsDistance(
            rootInternal.tree, rg, rootInternal.nodeName.nodeToName,
            rootPendant.tree, rp, rootPendant.nodeName.nodeToName,
        )).toBe(0);
    });

    it('the three distinct 4-leaf topologies dedupe to exactly 3', () => {
        const mk = (nwk: string) => parseTreeAndMSA(nwk,
            new Map([['a', 'A'], ['b', 'A'], ['c', 'A'], ['d', 'A'], ['e', '*'], ['f', '*'], ['g', '*']]),
            dnaAlphabet).history;
        const trees = [
            mk('((a:1,b:1)e:1,(c:1,d:1)f:1)g;'),
            mk('((a:1,c:1)e:1,(b:1,d:1)f:1)g;'),
            mk('((a:1,d:1)e:1,(b:1,c:1)f:1)g;'),
        ];
        expect(distinctTopologyCount(trees)).toBe(3);
    });
});

describe('topology-trace ESS degeneracy guard', () => {
    // Two distinct 4-leaf topologies.
    const hAB = parseTreeAndMSA(
        '((a:1,b:1)e:1,(c:1,d:1)f:1)r;',
        new Map([['a', 'A-'], ['b', 'A-'], ['c', '-A'], ['d', '-A'], ['e', '*-'], ['f', '-*'], ['r', '**']]),
        dnaAlphabet,
    ).history;
    const hAC = parseTreeAndMSA(
        '((a:1,c:1)e:1,(b:1,d:1)f:1)r;',
        new Map([['a', 'A-'], ['c', 'A-'], ['b', '-A'], ['d', '-A'], ['e', '*-'], ['f', '-*'], ['r', '**']]),
        dnaAlphabet,
    ).history;

    it('distinctTopologyCount dedupes by RF split set', () => {
        expect(distinctTopologyCount(Array(10).fill(hAB))).toBe(1);
        expect(distinctTopologyCount([hAB, hAC, hAB, hAC])).toBe(2);
    });

    it('a frozen topology trace is flagged (not reported as converged)', () => {
        const frozen = Array(20).fill(hAB);
        // The bare estimator returns N for a constant RF trace — the artifact.
        expect(topologyTraceESS(frozen)).toBe(frozen.length);
        const g = topologyTraceESSGuarded(frozen);
        expect(g.frozen).toBe(true);
        expect(g.distinct).toBe(1);
    });

    it('a genuinely varying topology trace is not flagged frozen', () => {
        // Alternate the two topologies → RF trace varies → real (finite) ESS.
        const varying: History[] = [];
        for (let i = 0; i < 20; i++) varying.push(i % 2 === 0 ? hAB : hAC);
        const g = topologyTraceESSGuarded(varying);
        expect(g.frozen).toBe(false);
        expect(g.distinct).toBe(2);
        expect(Number.isFinite(g.ess)).toBe(true);
    });

    // hAB/hAC differ in BOTH topology and alignment (different leaf→column maps).
    // A 2-leaf tree (one topology) with two DIFFERENT alignments isolates the
    // "topology frozen, alignment varies" regime.
    const h2a = parseTreeAndMSA('(a:1,b:1)r;',
        new Map([['a', 'A'], ['b', 'A'], ['r', '*']]), dnaAlphabet).history;
    const h2b = parseTreeAndMSA('(a:1,b:1)r;',
        new Map([['a', 'A-'], ['b', '-A'], ['r', '**']]), dnaAlphabet).history;

    // distinctAlignmentCount / alignmentDistance compare by node id (valid WITHIN a
    // chain, where leaf ids are stable) — so fixtures must share a leaf labelling.
    // h2a/h2b are the same tree with two alignments ⇒ a clean same-id pair.
    it('distinctAlignmentCount dedupes by homology structure (same-id fixtures)', () => {
        expect(distinctAlignmentCount(Array(10).fill(hAB))).toBe(1);
        expect(distinctAlignmentCount([h2a, h2b])).toBe(2);   // same tree, two alignments
        expect(distinctAlignmentCount([h2a, h2a])).toBe(1);
    });

    it('mixedTraceESS is frozen-robust: excludes a frozen quantity, NaN iff both frozen', () => {
        // both frozen ⇒ no mixing to certify ⇒ NaN (the run stops on iters/wall instead)
        expect(mixedTraceESS(Array(20).fill(hAB))).toBeNaN();
        expect(mixedTraceESS(Array(20).fill(h2a))).toBeNaN();
        // topology frozen (2-leaf, one topology), alignment varies ⇒ = the alignment ESS
        const af: History[] = [];
        for (let i = 0; i < 20; i++) af.push(i % 2 === 0 ? h2a : h2b);
        expect(distinctTopologyCount(af)).toBe(1);            // topology frozen
        expect(distinctAlignmentCount(af)).toBe(2);           // alignment varies
        expect(mixedTraceESS(af)).toBe(alignmentTraceESS(af)); // min over {alignment} only
        // alignment frozen (constant), topology varies ⇒ = the topology ESS
        const tf: History[] = [];
        for (let i = 0; i < 20; i++) tf.push(i % 2 === 0 ? hAB : hAC);  // id-equal alignment, RF varies
        expect(distinctTopologyCount(tf)).toBe(2);            // topology varies (name-based)
        expect(distinctAlignmentCount(tf)).toBe(1);           // id-equal homology ⇒ "frozen"
        expect(mixedTraceESS(tf)).toBe(topologyTraceESS(tf)); // min over {topology} only
    });

    it('windowedStructureESS returns the SAME trace-ESS as the slow path, frozen→Infinity', () => {
        // A non-periodic pattern so the trace-ESS is exercised beyond the
        // degenerate alternating break-immediately path.
        const pat = [0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 1, 0, 0, 1, 0, 1];
        // alignment varies (h2a/h2b), topology frozen (2-leaf) ⇒ alignESS matches
        // alignmentTraceESS exactly; topoESS is Infinity.
        const aw: History[] = pat.map((b) => (b ? h2b : h2a));
        const we1 = windowedStructureESS(aw);
        expect(we1.alignESS).toBeCloseTo(alignmentTraceESS(aw), 10);
        expect(we1.topoESS).toBe(Infinity);
        // topology varies (hAB/hAC), alignment frozen by node-id ⇒ topoESS matches
        // topologyTraceESS exactly; alignESS is Infinity.
        const tw: History[] = pat.map((b) => (b ? hAC : hAB));
        const we2 = windowedStructureESS(tw);
        expect(we2.topoESS).toBeCloseTo(topologyTraceESS(tw), 10);
        expect(we2.alignESS).toBe(Infinity);
        // both frozen ⇒ both Infinity (1/ESS = 0 ⇒ neither group chased).
        const we3 = windowedStructureESS(Array(20).fill(hAB));
        expect(we3.alignESS).toBe(Infinity);
        expect(we3.topoESS).toBe(Infinity);
        // too-short window ⇒ both Infinity (no signal yet).
        expect(windowedStructureESS([h2a, h2b]).alignESS).toBe(Infinity);
    });
});
