/**
 * Round-trip tests for historyToCigarTree ↔ cigarTreeToHistory.
 *
 * The cigar-tree JSON is the only History serialization format the
 * project has — verify it's loss-less for the fields the MCMC kernel
 * needs (tree, branch lengths, sequences, pairwise alignments).
 */
import { historyToCigarTree, cigarTreeToHistory } from '../cigartree';
import { parseTreeAndMSA, isValidHistory } from '../history';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { TKF92Params } from '../tkf';
import { parseNewick, parseBranch, makeBranchKey } from '../tree';
import { SimulateHistory } from '../simulator';
import { seededRNG } from '../rng';
import { makeTKFLogLikelihood } from '../mcmc';

const dnaAlphabet: Alphabet = ['A', 'C', 'G', 'T'];

function dnaTkfParams(): TKF92Params {
    const mapping = createDummyAlphabetMapping(dnaAlphabet);
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) {
        if (i !== j) Q.setRate(i, j, 0.2);
    }
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda: 0.1, mu: 0.12, r: 0.5 } };
}

describe('cigartree round-trip', () => {
    it('parsed MSA → cigarTree → history preserves tree, branches, seqs, alignments', async () => {
        const original = parseTreeAndMSA(
            '((a:0.3,b:0.2)e:0.1,(c:0.25,d:0.15)f:0.1)g;',
            new Map([
                ['a', 'AC-T'],
                ['b', 'AGAT'],
                ['c', '-CAT'],
                ['d', 'ACAA'],
                ['e', '*C*T'],
                ['f', '*CA*'],
                ['g', '*C*T'],
            ]),
            dnaAlphabet,
        ).history;
        expect(isValidHistory(original)).toBe(true);

        const ct = historyToCigarTree(original, undefined, dnaAlphabet);
        const restored = cigarTreeToHistory(ct, dnaAlphabet);
        expect(isValidHistory(restored)).toBe(true);

        // Same branch set (modulo node-ID re-numbering, but Newick IDs are
        // stable via nodeName).
        const origIDs = [...original.nodeName.nameToNode.keys()].sort();
        const restIDs = [...restored.nodeName.nameToNode.keys()].sort();
        expect(restIDs).toEqual(origIDs);

        // Each branch's length and CIGAR match.
        for (const bk of original.tree) {
            const [a, b] = parseBranch(bk);
            const nameA = original.nodeName.nodeToName.get(a)!;
            const nameB = original.nodeName.nodeToName.get(b)!;
            const aR = restored.nodeName.nameToNode.get(nameA)!;
            const bR = restored.nodeName.nameToNode.get(nameB)!;
            const bkR = makeBranchKey(aR, bR);
            expect(restored.tree.has(bkR)).toBe(true);
            expect(restored.branchLength.get(bkR)).toBeCloseTo(original.branchLength.get(bk)!, 12);
            // Pairs should match exactly.
            const pwOrig = original.pairwise.get(a, b)!;
            const pwRest = restored.pairwise.get(aR, bR)!;
            expect(pwRest.getPairs()).toEqual(pwOrig.getPairs());
        }

        // Sequences match by id.
        for (const [name, n] of original.nodeName.nameToNode) {
            const nR = restored.nodeName.nameToNode.get(name);
            if (nR === undefined) continue;
            const origSeq = original.seqs.get(n);
            const restSeq = restored.seqs.get(nR);
            expect(restSeq).toEqual(origSeq);
        }
    });

    it('simulated history → cigarTree → history yields the same target log-likelihood', async () => {
        const params = dnaTkfParams();
        const { tree, branchLengths, nodeNames } = parseNewick('((a:0.3,b:0.2)e:0.1,(c:0.25,d:0.15)f:0.1)g;');
        const nameToNode = new Map<string, number>();
        const nodeToName = new Map<number, string>();
        nodeNames.forEach((name, idx) => { nameToNode.set(name, idx); nodeToName.set(idx, name); });
        const original = SimulateHistory(seededRNG(2026),
            tree, branchLengths, nameToNode.get('g')!,
            { nameToNode, nodeToName }, params);
        const ct = historyToCigarTree(original, undefined, dnaAlphabet);
        const restored = cigarTreeToHistory(ct, dnaAlphabet);
        const logL = await makeTKFLogLikelihood(params);
        expect(await logL(restored)).toBeCloseTo(await logL(original), 9);
    });
});
