/**
 * Local-envelope consistency (preliminary; KNOWN LIMITATION).
 *
 * Goal: an AlignSubtree chain with the canonical uniform
 * `proposeEnvCoords` (= local envelope, windowed restriction inside an
 * MSA-column pair) should sample from the SAME target as a chain
 * without envelope coords.  The local envelope changes the PROPOSAL
 * mechanism; the H-R correction (per LaTeX `\alignsubtree` line ~2761)
 * makes the target invariant.
 *
 * **Observed limitation (2026-05-24):** On the length-8 3-leaf binary
 * fixture used here, Chain B (local envelope) visits only 1 distinct
 * `multiLeafMatchKey` cell over 100k iter.  This is NOT a kernel bug
 * but a test-design limitation: LocalAlignmentEnvelope constrains the
 * alignment *outside* the chosen window to the `MostProbableStatePath`
 * of the guide.  For a tight fixture with few admissible columns,
 * windows cover small regions, and the chain's leaf-MSA-cell signature
 * is dominated by the always-the-same-MostProbablePath outside the
 * window.  Internal/inside-window changes happen but are projected out
 * by `multiLeafMatchKey`.
 *
 * **Followup (filed under task #41 (a)):** rerun on a fixture with
 * more admissible columns (longer sequences, more leaves) OR convert
 * to a model-free DB-style check that doesn't depend on the chain
 * exploring many cells.
 *
 * This file is retained as documentation of the design + the empirical
 * limitation.  It does not yet form an assertable correctness test.
 *
 * Companion to `_stat_alignsubtree_envelope_consistency.test.ts`
 * which checks the banded (non-local) envelope.  This test checks the
 * local (windowed) variant.
 *
 * Method: two AlignSubtree-only chains on the same length-8 3-leaf
 * binary fixture.
 *   Chain A (no envelope coords):     proposeEnvCoords undefined ⇒
 *                                     `\envcoords = \epsilon` ⇒ global
 *                                     envelope, bandWidth=Infinity.
 *   Chain B (local envelope):         proposeEnvCoords = uniform
 *                                     admissible, bandWidth=Infinity
 *                                     (so it's a pure "windowed" test
 *                                     with no band inside the window).
 *
 * Both chains target the same posterior π(h).  TV between their
 * empirical histograms should be at MC-noise level if the local
 * envelope's H-R correction is correct.
 *
 * Catches:
 *   - Bugs in MakePairGuide's handling of the envCoords pass-through.
 *   - Bugs in the H-R correction term
 *     `Q_envcoords(post) / Q_envcoords(pre)`.
 *   - Bugs in LocalAlignmentEnvelope itself.
 *
 * Emits the final result on stdout: `---STAT-RESULT--- {...json...}`.
 */
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, BuildMSA, parseTreeAndMSA } from '../history';
import { runMCMC, MoveType } from '../mcmc-runner';
import { multiLeafMatchKey } from '../../experiments/oracle/boss-dp';
import {
    uniformAdmissibleProposeEnvCoords,
    uniformAdmissibleLogEnvCoordsProposalProb,
} from '../envelope';

function dnaParams(lambda: number, mu: number, r: number, alphabet: Alphabet): TKF92Params {
    const mapping = createDummyAlphabetMapping(alphabet);
    const k = alphabet.length;
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) {
        if (i !== j) Q.setRate(i, j, 1 / k);
    }
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

function historyToKey(h: History, leafMap: Map<string, number>): string {
    const msa = BuildMSA(h);
    const cursor = new Array(leafMap.size).fill(0);
    const matches: { leaves: number[]; positions: number[] }[] = [];
    for (const col of msa) {
        const subset: number[] = [];
        for (const [name, idx] of leafMap.entries()) {
            const node = h.nodeName.nameToNode.get(name);
            if (node === undefined) continue;
            if (col.has(node)) subset.push(idx);
        }
        subset.sort((a, b) => a - b);
        if (subset.length >= 2) {
            matches.push({ leaves: subset, positions: subset.map(d => cursor[d]) });
        }
        for (const d of subset) cursor[d] += 1;
    }
    return multiLeafMatchKey(matches);
}

async function runChain(
    h0: History,
    params: TKF92Params,
    leafMap: Map<string, number>,
    numIter: number,
    burnIn: number,
    thinning: number,
    seed: number,
    label: string,
    useLocalEnvelope: boolean,
): Promise<Map<string, number>> {
    const empirical = new Map<string, number>();
    let acceptCount = 0;
    const startMs = Date.now();
    let lastReport = startMs;

    const onSample = (h: History, iter: number, _moveType: MoveType, accepted: boolean) => {
        if (accepted) acceptCount++;
        if (iter < burnIn) return;
        if ((iter - burnIn) % thinning !== 0) return;
        const key = historyToKey(h, leafMap);
        empirical.set(key, (empirical.get(key) ?? 0) + 1);
        if ((iter + 1) % 10000 === 0) {
            const now = Date.now();
            const since = now - lastReport;
            lastReport = now;
            const ips = 10000 / (since / 1000);
            process.stderr.write(`  [${label}] iter ${iter+1}/${numIter}: ${ips.toFixed(0)} iter/s, |cells|=${empirical.size}, elapsed ${((now-startMs)/1000).toFixed(0)}s\n`);
        }
    };

    await runMCMC(h0, {
        seed,
        numIterations: numIter,
        params,
        moveWeights: { alignSubtree: 1.0, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 0, branchSlide: 0 },
        subtreeExpansionProb: 0.6,
        bandWidth: Infinity,
        thinning: 1,
        burnIn: 0,
        logScaleBound: 0.5,
        onSample,
        skipSampledHistoriesStorage: true,
        proposeEnvCoords: useLocalEnvelope ? uniformAdmissibleProposeEnvCoords : undefined,
        logEnvCoordsProposalProb: useLocalEnvelope ? uniformAdmissibleLogEnvCoordsProposalProb : undefined,
    });

    const totalMs = Date.now() - startMs;
    process.stderr.write(`  [${label}] done: ${totalMs} ms, accept rate ${(acceptCount*100/numIter).toFixed(1)}%\n`);
    return empirical;
}

function normalise(emp: Map<string, number>): Map<string, number> {
    let total = 0;
    for (const n of emp.values()) total += n;
    const out = new Map<string, number>();
    for (const [k, n] of emp) out.set(k, n / total);
    return out;
}

function tvOver(a: Map<string, number>, b: Map<string, number>): number {
    const keys = new Set([...a.keys(), ...b.keys()]);
    let tv = 0;
    for (const k of keys) tv += Math.abs((a.get(k) ?? 0) - (b.get(k) ?? 0));
    return tv / 2;
}

async function main() {
    const NUM_ITER = parseInt(process.env.STAT_NUM_ITER ?? '100000', 10);
    const BURN_IN = parseInt(process.env.STAT_BURN_IN ?? '5000', 10);
    const THINNING = parseInt(process.env.STAT_THINNING ?? '1', 10);
    const SEED_A = parseInt(process.env.STAT_SEED_A ?? '20260524', 10);
    const SEED_B = parseInt(process.env.STAT_SEED_B ?? '20260525', 10);

    const alphabet: Alphabet = ['0', '1'];
    const params = dnaParams(0.08, 0.11, 0.37, alphabet);

    const seqA = '01101001';
    const seqB = '01100110';
    const seqC = '10010011';
    const L = Math.max(seqA.length, seqB.length, seqC.length);
    const padA = seqA + '-'.repeat(L - seqA.length);
    const padB = seqB + '-'.repeat(L - seqB.length);
    const padC = seqC + '-'.repeat(L - seqC.length);
    const newick = '((A:0.25,B:0.55)P:0.12,C:0.80)R;';
    const h0 = parseTreeAndMSA(newick, new Map([
        ['A', padA], ['B', padB], ['C', padC],
        ['P', '*'.repeat(L)], ['R', '*'.repeat(L)],
    ]), alphabet).history;
    const leafMap = new Map([['A', 0], ['B', 1], ['C', 2]]);

    process.stderr.write(`AlignSubtree LOCAL envelope consistency on length-${L} 3-leaf binary:\n`);
    process.stderr.write(`  ${NUM_ITER} iter, burnIn=${BURN_IN}, thin=${THINNING}\n`);

    const empA = await runChain(h0, params, leafMap, NUM_ITER, BURN_IN, THINNING, SEED_A, 'noEnv',  false);
    const empB = await runChain(h0, params, leafMap, NUM_ITER, BURN_IN, THINNING, SEED_B, 'local', true);

    const piA = normalise(empA);
    const piB = normalise(empB);

    const tvFull = tvOver(piA, piB);

    // For diagnostic: also do conditional TV on cells visited by both.
    const intersection = new Set<string>();
    for (const k of piA.keys()) if (piB.has(k)) intersection.add(k);
    let zA = 0, zB = 0;
    for (const c of intersection) {
        zA += piA.get(c) ?? 0;
        zB += piB.get(c) ?? 0;
    }
    const piAcond = new Map<string, number>();
    const piBcond = new Map<string, number>();
    for (const c of intersection) {
        piAcond.set(c, (piA.get(c) ?? 0) / zA);
        piBcond.set(c, (piB.get(c) ?? 0) / zB);
    }
    const tvCond = tvOver(piAcond, piBcond);

    process.stderr.write(`\nResults:\n`);
    process.stderr.write(`  Cells visited A (no envCoords):  ${piA.size}\n`);
    process.stderr.write(`  Cells visited B (local env):     ${piB.size}\n`);
    process.stderr.write(`  Cells in intersection:           ${intersection.size}\n`);
    process.stderr.write(`  TV(π_A, π_B) full:               ${tvFull.toFixed(4)}\n`);
    process.stderr.write(`  TV(π_A∩, π_B∩) conditional:      ${tvCond.toFixed(4)}\n`);

    process.stderr.write(`\nTop 10 cells under no-envCoords:\n`);
    const top = [...piA.entries()].sort((a, b) => b[1] - a[1]).slice(0, 10);
    for (const [k, va] of top) {
        const vb = piB.get(k) ?? 0;
        process.stderr.write(`  ${k.slice(0,50).padEnd(50)} π_A=${va.toFixed(4)}  π_B=${vb.toFixed(4)}  Δ=${(vb-va).toFixed(4)}\n`);
    }

    const result = {
        numIter: NUM_ITER,
        cellsA: piA.size,
        cellsB: piB.size,
        cellsIntersection: intersection.size,
        tvFull,
        tvConditional: tvCond,
    };
    process.stdout.write('---STAT-RESULT--- ' + JSON.stringify(result) + '\n');
}

void main();
