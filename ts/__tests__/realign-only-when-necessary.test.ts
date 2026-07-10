/**
 * F2.10 Part 1 — `realignOnlyWhenNecessary` predicate (`\secref{minimalrealignenvelope}`).
 *
 * Unit tests for the DB-safe PGA→PG / NNIA→NNI dispatch downgrade's decision predicate:
 * `crossTopologyPersistentMatches` / `allMatchesPersistent`.  The predicate is a PURE
 * function of the INVARIANT attachment `{i,j,k,l,n,x}` + the current history (never of a
 * sampled midpoint/guide/rng), modelled on the carried-homology construction
 * `buildCarriedHPrime` / `nearFarEndpoints` (x's matches carry through the NEAR endpoint
 * of the target edge).  Conservativeness: when a pendant match would NOT carry faithfully
 * it is reported NON-persistent, so `allMatchesPersistent` (⇒ downgrade) is only true when
 * the non-realigning \prunegraft reproduces x's homology.
 */
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { TKF92Params } from '../tkf';
import { History, BuildMSA, parseTreeAndMSA } from '../history';
import { GetPair } from '../msa';
import { Node, degree, makeBranchKey } from '../tree';
import {
    crossTopologyPersistentMatches, allMatchesPersistent, InvariantAttachment,
    neighboursOf, enumerateAttachmentCandidates, orientGibbsTarget,
} from '../mcmc-runner';
import { pruneGraftForward } from '../mcmc';
import { mersenneTwisterRNG, forkRng } from '../rng';

function dnaParams(lambda: number, mu: number, r: number, alphabet: Alphabet): TKF92Params {
    const mapping = createDummyAlphabetMapping(alphabet);
    const k = alphabet.length;
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) if (i !== j) Q.setRate(i, j, 1 / k);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

const ALPHABET: Alphabet = ['0', '1'];

/** Build an attachment `{i,j,k,l,n,x}` for the prune node `x` off internal node `j`,
 *  grafting onto `targetLeaf`'s incident branch, via the production orient helper. */
function makeAttachment(h: History, jName: string, xName: string, targetLeaf: string): InvariantAttachment {
    const j = h.nodeName.nameToNode.get(jName)!;
    const x = h.nodeName.nameToNode.get(xName)!;
    const nbrs = neighboursOf(j, h.tree);
    const cands = enumerateAttachmentCandidates(h.tree, j, x, nbrs, false);
    const tLeaf = h.nodeName.nameToNode.get(targetLeaf)!;
    // Find the candidate branch incident to the target leaf.
    const cand = cands.find(c => c.n === tLeaf || c.l === tLeaf);
    if (!cand) throw new Error(`no candidate incident to ${targetLeaf}`);
    return { i: cand.i, j, k: cand.k, l: cand.l, n: cand.n, x };
}

/** x-residue → set of MSA columns it occupies matched to a partner `p`. */
function xMatchedTo(h: History, x: Node, p: Node): Set<number> {
    const s = new Set<number>();
    for (const [, px] of GetPair(BuildMSA(h), p, x).getPairs()) s.add(px);
    return s;
}

describe('F2.10 Part 1 — realignOnlyWhenNecessary predicate', () => {
    // Unrooted tree, R + Q both internal degree-3: R~{A,B,Q}, Q~{C,D,R}.  Prune x=A off
    // j=R, graft onto the (Q,C) branch.  x's matches carry through the near endpoint of
    // (Q,C) — which is Q (reached first walking A→R→Q).
    const newick = '(A:0.4,B:0.4,(C:0.4,D:0.4)Q:0.4)R;';

    test('gapless fixture ⇒ every pendant match persists ⇒ allMatchesPersistent', () => {
        // Fully gapless MSA: every node (leaves + internals) has a residue in every column.
        const msa = new Map([
            ['A', '011'], ['B', '011'], ['C', '011'], ['D', '011'],
            ['Q', '011'], ['R', '011'],
        ]);
        const h = parseTreeAndMSA(newick, msa, ALPHABET).history;
        const att = makeAttachment(h, 'R', 'A', 'C');
        // Sanity: j=R is internal degree 3, near endpoint is Q (=l).
        expect(degree(att.j, h.tree)).toBeGreaterThanOrEqual(3);
        expect(h.nodeName.nodeToName.get(att.l)).toBe('Q');

        const a_jx = GetPair(BuildMSA(h), att.j, att.x);
        const persistent = crossTopologyPersistentMatches(h, att);
        // Every one of x's 3 matches to j carries (x co-columnar with Q everywhere).
        expect(a_jx.size()).toBe(3);
        expect(persistent.length).toBe(3);
        expect(persistent).toEqual(a_jx.getPairs());
        expect(allMatchesPersistent(h, att)).toBe(true);
    });

    test('downgraded PG reproduces x\'s homology on the all-persistent fixture', async () => {
        const msa = new Map([
            ['A', '011'], ['B', '011'], ['C', '011'], ['D', '011'],
            ['Q', '011'], ['R', '011'],
        ]);
        const h = parseTreeAndMSA(newick, msa, ALPHABET).history;
        const att = makeAttachment(h, 'R', 'A', 'C');
        const params = dnaParams(0.08, 0.11, 0.37, ALPHABET);
        // x=A's homology to a partner it does NOT reach through j (leaf C, on the graft
        // side) is all-match in the original.
        const xC = att.n; // C
        const before = xMatchedTo(h, att.x, xC);
        expect(before).toEqual(new Set([0, 1, 2]));

        // Run the actual downgraded (non-realigning) forward at this attachment.
        const lLn = h.branchLength.get([...h.tree].find(bk => {
            const [a, b] = [att.l, att.n];
            return bk === Math.min(a, b) * 2 ** 26 + Math.max(a, b);
        })!)!;
        const lJx = h.branchLength.get(makeBranchKey(att.j, att.x))!;
        const bd = await pruneGraftForward(
            forkRng(mersenneTwisterRNG(7)), att.i, att.j, att.x, att.l, att.n, h,
            0.5 * lLn, lJx, params, Infinity,
        );
        expect(bd.valid).toBe(true);
        // The carried regraft keeps x fully matched to C (same homology) — the realign was
        // unnecessary, PG reproduces the same MSA for x.
        const after = xMatchedTo(bd.h_prime, att.x, xC);
        expect(after).toEqual(before);
    });

    test('an x residue inserted relative to j is not a pendant match; the rest still carry', () => {
        // A has an EXTRA residue (col 1) that only A occupies (an insertion): j=R is
        // gapped there, so is Q.  A's other residues (cols 0,2) match everyone.
        //   col:  0 1 2 3
        //   A:    0 1 1 1
        //   R:    0 - 1 1
        //   Q:    0 - 1 1   (etc.)
        const msa = new Map([
            ['A', '0111'], ['B', '0-11'], ['C', '0-11'], ['D', '0-11'],
            ['Q', '0-11'], ['R', '0-11'],
        ]);
        const h = parseTreeAndMSA(newick, msa, ALPHABET).history;
        const att = makeAttachment(h, 'R', 'A', 'C');
        const a_jx = GetPair(BuildMSA(h), att.j, att.x); // A matches R at cols {0,2,3}
        const persistent = crossTopologyPersistentMatches(h, att);
        // The inserted A-residue (x-pos 1) is not matched to R at all, so a_jx has 3 pairs;
        // all 3 also carry to Q (Q present at cols 0,2,3) ⇒ still all persistent here.
        expect(a_jx.size()).toBe(3);
        expect(persistent.length).toBe(3);
        expect(allMatchesPersistent(h, att)).toBe(true);
    });

    test('a j↔x match whose column is GAPPED at the near endpoint ⇒ NON-persistent (conservative)', () => {
        // A matches R at col 1, but the near endpoint Q is GAPPED at col 1 — so carrying
        // that A-residue through Q would change its homology.  It must be reported
        // non-persistent, and allMatchesPersistent must be FALSE (do not downgrade).
        //   col:  0 1 2
        //   A:    0 1 1
        //   R:    0 1 1
        //   Q:    0 - 1    (Q gapped at col 1)
        const msa = new Map([
            ['A', '011'], ['B', '011'], ['C', '0-1'], ['D', '0-1'],
            ['Q', '0-1'], ['R', '011'],
        ]);
        const h = parseTreeAndMSA(newick, msa, ALPHABET).history;
        const att = makeAttachment(h, 'R', 'A', 'C');
        expect(h.nodeName.nodeToName.get(att.l)).toBe('Q');
        const a_jx = GetPair(BuildMSA(h), att.j, att.x); // A↔R at x-pos {0,1,2}
        expect(a_jx.size()).toBe(3);
        const persistent = crossTopologyPersistentMatches(h, att);
        // x-pos 1 (A's col-1 residue) is NOT co-columnar with Q ⇒ dropped.
        const persistentXPos = persistent.map(([, px]) => px).sort((p, q) => p - q);
        expect(persistentXPos).toEqual([0, 2]);
        expect(allMatchesPersistent(h, att)).toBe(false);
    });

    test('empty pendant (x fully inserted vs j) ⇒ vacuously all-persistent', () => {
        // A shares NO column with R (A occupies cols where R is gapped and vice versa).
        //   col:  0 1 2 3
        //   A:    0 1 - -
        //   R:    - - 0 1
        //   Q:    - - 0 1
        //   C:    - - 0 1
        const msa = new Map([
            ['A', '01--'], ['B', '--01'], ['C', '--01'], ['D', '--01'],
            ['Q', '--01'], ['R', '--01'],
        ]);
        const h = parseTreeAndMSA(newick, msa, ALPHABET).history;
        const att = makeAttachment(h, 'R', 'A', 'C');
        const a_jx = GetPair(BuildMSA(h), att.j, att.x);
        expect(a_jx.size()).toBe(0);                       // no pendant match to disturb
        expect(crossTopologyPersistentMatches(h, att)).toEqual([]);
        expect(allMatchesPersistent(h, att)).toBe(true);   // vacuously
    });

    test('orientation invariant: near endpoint used regardless of l/n labelling', () => {
        // orientGibbsTarget always labels l = the endpoint reachable from j; nearFarEndpoints
        // must agree that l is the endpoint x's matches carry through.
        const msa = new Map([
            ['A', '01'], ['B', '01'], ['C', '01'], ['D', '01'], ['Q', '01'], ['R', '01'],
        ]);
        const h = parseTreeAndMSA(newick, msa, ALPHABET).history;
        const j = h.nodeName.nameToNode.get('R')!;
        const x = h.nodeName.nameToNode.get('A')!;
        const nbrs = neighboursOf(j, h.tree);
        const cands = enumerateAttachmentCandidates(h.tree, j, x, nbrs, false);
        // Every candidate must orient (non-null) and its near endpoint (l) must be reachable
        // from j (the invariant that keeps the carry symmetric).
        for (const c of cands) {
            const o = orientGibbsTarget(h.tree, j, x, nbrs, c.targetBranch);
            expect(o).not.toBeNull();
            expect(o!.l).toBe(c.l);
        }
        expect(cands.length).toBeGreaterThan(0);
    });
});
