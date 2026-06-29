/**
 * F2.8 Inc 6c — DB (flux) gate for the shared genuine-NNI topology move.
 *
 * The single-try shared-NNI move (`proposeSharedTopologyStep`) reduces EXACTLY to
 * the validated single-family NNIAlign (`tryTkfdpTopology`) at N=1, and the
 * once-counting of the shared priors is pinned by the fast unit gate in
 * `multifamily-sharedtree.test.ts`.  This long gate adds the standard REVERSIBILITY
 * check: a chain that interleaves the shared-topology move with a shared-b_e
 * scaling move (keeping b_e stationary) must, at stationarity, exhibit balanced
 * per-quartet flux — `count(A→B) ≈ count(B→A)` for every topology pair.  An
 * imbalance would betray an inconsistent Σ_f composition or offset Jacobian.
 *
 * (Flux DB is blind to a WRONG-but-consistent stationary — that axis is covered
 * by the once-counting gate + the N=1 exact reduction; this gate covers
 * reversibility of the Σ_f composition itself.)
 */
import {
    runSharedTreeMultiFamilyMCMC, proposeSharedTopologyStep, proposeSharedTopologyMTM, makeSharedTreeGlobalTarget,
    scaleBranchLengths, RATE_MULTIPLIER_SLOT,
} from '../multifamily-sharedtree';
import { globalMetropolisStep } from '../multifamily-mcmc';
import { buildTargetConfig } from '../mcmc-runner';
import { emptyExtraState, StateSlot } from '../priors';
import { parseTreeAndMSA, History, suppressDegree2Nodes } from '../history';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { TKF92Params } from '../tkf';
import { BranchLengthMap, parseBranch } from '../tree';
import { mersenneTwisterRNG } from '../rng';

void runSharedTreeMultiFamilyMCMC; // (kept import parity with the unit test)

const dna: Alphabet = ['A', 'C', 'G', 'T'];
function dnaParams(): TKF92Params {
    const m = new DenseRateMatrix(createDummyAlphabetMapping(dna));
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) m.setRate(i, j, 0.25);
    m.setNegativeDiagonal();
    return { sub: m, indel: { lambda: 0.03, mu: 0.05, r: 0.4 } };
}
const TREE = '((a:0.3,b:0.3)e:0.3,(c:0.3,d:0.3)f:0.3)g;';
const mk = (seqs: Record<string, string>): History =>
    suppressDegree2Nodes(parseTreeAndMSA(TREE, new Map(Object.entries(seqs)), dna).history);
// Weakly-identified data ⇒ all three quartets are visited (good flux mixing).
const famA = (): History => mk({ a: 'ACGT', b: 'AGGT', c: 'TCGA', d: 'TCGT', e: '****', f: '****', g: '****' });
const famB = (): History => mk({ a: 'ACGA', b: 'TCGT', c: 'ACGT', d: 'TGGA', e: '****', f: '****', g: '****' });
const bEslot = (bE: BranchLengthMap): StateSlot => ({ kind: 'RealMap', value: bE });

/** Canonical UNROOTED QUARTET key: the leaf bipartition across the internal edge
 *  (degree-3 both ends).  This is invariant to internal-node-id RELABELLINGS that
 *  the prune/graft surgery induces — using the raw branch-key set instead would
 *  fragment one quartet into several rare transient sub-states (noisy flux,
 *  per the DP-6 "fine-key imbalance = non-stationarity" finding). */
function quartetKey(h: History): string {
    const adj = new Map<number, number[]>();
    for (const bk of h.tree) { const [u, v] = parseBranch(bk); (adj.get(u) ?? adj.set(u, []).get(u)!).push(v); (adj.get(v) ?? adj.set(v, []).get(v)!).push(u); }
    const isLeaf = (nd: number): boolean => (adj.get(nd)?.length ?? 0) === 1;
    let edge: [number, number] | null = null;
    for (const bk of h.tree) { const [u, v] = parseBranch(bk); if (!isLeaf(u) && !isLeaf(v)) { edge = [u, v]; break; } }
    if (edge === null) return 'star';
    const [a, b] = edge;
    const n2n = h.nodeName.nodeToName;
    const sideLeaves = (start: number, avoid: number): string[] => {
        const seen = new Set([start]); const stk = [start]; const out: string[] = [];
        while (stk.length) { const c = stk.pop()!; if (isLeaf(c) && n2n.has(c)) out.push(n2n.get(c)!); for (const nb of adj.get(c) ?? []) if (nb !== avoid && !seen.has(nb)) { seen.add(nb); stk.push(nb); } }
        return out.sort();
    };
    const sa = sideLeaves(a, b).join(''); const sb = sideLeaves(b, a).join('');
    return sa < sb ? `${sa}|${sb}` : `${sb}|${sa}`;     // canonical (smaller side first)
}

async function runFluxDB(dataGuidedBeta: number | undefined, K = 1): Promise<{ maxZ: number; pairsChecked: number }> {
    const base = dnaParams();
    const h0 = famA();
    const families = [
        { history: h0, extra: new Map<string, StateSlot>([[RATE_MULTIPLIER_SLOT, { kind: 'RealArray', value: [1] }]]) },
        { history: famB(), extra: new Map<string, StateSlot>([[RATE_MULTIPLIER_SLOT, { kind: 'RealArray', value: [1] }]]) },
    ];
    const rate = [1, 1];
    const config = { seed: 1, numIterations: 1, params: base, moveWeights: {} } as never;
    const { targetConfig } = buildTargetConfig([], undefined);
    const blLP = (bE: BranchLengthMap): number => { let s = 0; for (const v of bE.values()) s += -v; return s; };
    const target = makeSharedTreeGlobalTarget(families, rate, config, [], targetConfig, blLP);

    let currentGlobal = new Map<string, StateSlot>([['tree.branchLengths', bEslot(h0.branchLength)]]);
    let currentLL = await target.familyDataLogLik(currentGlobal);

    const tRng = mersenneTwisterRNG(20260629);
    const gRng = mersenneTwisterRNG(98765);
    const STEPS = 12000, BURN = 2000;
    const flux = new Map<string, number>();   // "A->B" counts (A != B)
    let prev = quartetKey(families[0].history);

    for (let s = 0; s < STEPS; s++) {
        const r = K > 1
            ? await proposeSharedTopologyMTM(tRng, (123457 + s) >>> 0, families, rate, currentGlobal, currentLL, config, target, blLP, () => 0, Infinity, Infinity, K, dataGuidedBeta)
            : await proposeSharedTopologyStep(tRng, (123457 + s) >>> 0, families, rate, currentGlobal, currentLL, config, target, blLP, () => 0, Infinity, Infinity, dataGuidedBeta);
        if (r.accepted) { currentGlobal = r.currentGlobal; currentLL = r.currentLL; }
        const cur = quartetKey(families[0].history);
        if (s >= BURN && cur !== prev) flux.set(`${prev}->${cur}`, (flux.get(`${prev}->${cur}`) ?? 0) + 1);
        prev = cur;

        // shared-b_e scaling move — keeps b_e stationary so the topology chain is
        // sampled from the true marginal (not a drifting b_e).
        const logAlpha = (gRng() * 2 - 1) * 0.12;
        const bENow = currentGlobal.get('tree.branchLengths')!.value as BranchLengthMap;
        const bENew = scaleBranchLengths(bENow, Math.exp(logAlpha));
        const cand = new Map(currentGlobal);
        cand.set('tree.branchLengths', bEslot(bENew));
        const gres = await globalMetropolisStep(gRng, currentGlobal, currentLL, { proposed: cand, logHR: bENew.size * logAlpha }, target);
        if (gres.accepted) { currentGlobal = gres.globalExtra; currentLL = gres.currentLL; }
    }

    const seen = new Set<string>();
    let maxZ = 0, pairsChecked = 0;
    for (const [k, cAB] of flux) {
        const [a, b] = k.split('->');
        const dedup = a < b ? `${a}|${b}` : `${b}|${a}`;
        if (seen.has(dedup)) continue;
        seen.add(dedup);
        const cBA = flux.get(`${b}->${a}`) ?? 0;
        const tot = cAB + cBA;
        if (tot < 30) continue;
        maxZ = Math.max(maxZ, Math.abs(cAB - cBA) / Math.sqrt(tot));
        pairsChecked++;
    }
    return { maxZ, pairsChecked };
}

describe('shared topology move — flux DB (reversibility)', () => {
    test('UNIFORM NNI: balanced per-quartet flux count(A→B) ≈ count(B→A)', async () => {
        const { maxZ, pairsChecked } = await runFluxDB(undefined);
        // eslint-disable-next-line no-console
        console.log(`uniform-NNI flux DB: ${pairsChecked} pair(s), maxZ=${maxZ.toFixed(2)}`);
        expect(pairsChecked).toBeGreaterThan(0);
        expect(maxZ).toBeLessThan(4.0);
    });

    test('DATA-GUIDED SPR (lever 2): the ∝-pooled-likelihood selection stays reversible', async () => {
        // DB-exact for any β: the pooled carried-substitution selection is fully
        // Hastings-corrected (logQ_rev − logQ_fwd), so the flux stays balanced.
        const { maxZ, pairsChecked } = await runFluxDB(0.3);
        // eslint-disable-next-line no-console
        console.log(`data-guided flux DB: ${pairsChecked} pair(s), maxZ=${maxZ.toFixed(2)}`);
        expect(pairsChecked).toBeGreaterThan(0);
        expect(maxZ).toBeLessThan(4.0);
    });

    test('MTM K>1 UNIFORM (lever 1): the reverse reference set keeps the flux balanced', async () => {
        // K>1 exercises the (K−1)-reverse-trial reference set + the pooled
        // selection ∝ exp(Σ_f logWfam) — the parts the single-try never hits.
        const { maxZ, pairsChecked } = await runFluxDB(undefined, 4);
        // eslint-disable-next-line no-console
        console.log(`MTM-K4 uniform flux DB: ${pairsChecked} pair(s), maxZ=${maxZ.toFixed(2)}`);
        expect(pairsChecked).toBeGreaterThan(0);
        expect(maxZ).toBeLessThan(4.0);
    });

    test('MTM K>1 DATA-GUIDED (lever 1+2): pooled MTM + pooled selection stays reversible', async () => {
        const { maxZ, pairsChecked } = await runFluxDB(0.3, 4);
        // eslint-disable-next-line no-console
        console.log(`MTM-K4 data-guided flux DB: ${pairsChecked} pair(s), maxZ=${maxZ.toFixed(2)}`);
        expect(pairsChecked).toBeGreaterThan(0);
        expect(maxZ).toBeLessThan(4.0);
    });
});
