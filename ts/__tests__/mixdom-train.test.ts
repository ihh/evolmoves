/**
 * MixDom parameter-training foundation (#240b): the segmentation forward-backward
 * `mixdomSegmentPosteriors` (LaTeX `\secref{mixdomtrain}`).  Validates the responsibilities + segment
 * statistics that the per-domain HR / top-level moves weight by:
 *   - forward-backward consistency β̄(0)=logZ (the function throws otherwise; here we also check logZ
 *     matches `mixdomForwardDP`);
 *   - `Σ_d γ_d(j)=1` (every column lies in exactly one block of one class);
 *   - `Σ_d E[n^dom_d]=E[D]` and `E[D]≥1`;
 *   - against a BRUTE-FORCE enumeration of all (partition, class-labelling)s on a tiny fixture: the
 *     per-column-per-class responsibility and `E[D]` match the exact partition posterior.
 */
import * as fs from 'fs';
import * as path from 'path';
import { parseTreeAndMSA, BuildMSA, History } from '../history';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import {
    mixdomPrecompute, mixdomForwardDP, mixdomBlockG, mixdomSegmentPosteriors, mixdomForwardLogZ,
    mixDomParamsFromSlots, mixDomSlotsFromParams,
    MIXDOM_SLOT_FREQ, MIXDOM_SLOT_EXCH, MIXDOM_SLOT_INDEL, MIXDOM_SLOT_KAPPA, MIXDOM_SLOT_NU, MIXDOM_INDEL_PER_DOMAIN,
    MixDomParams, MixDomDomain,
} from '../substmodels/mixdom';
import { mixdomTrainTarget } from '../substmodels/mixdom-train';
import { holmesRubinMixDomEStep, holmesRubinEStep } from '../substmodels/holmes-rubin';
import { StateSlot, ChainState } from '../priors';
import { TKF92Params } from '../tkf';

const ORACLE = JSON.parse(fs.readFileSync(
    path.join(__dirname, '__data__', 'mixdom-sim-oracle.json'), 'utf8'));
const ALPHA: Alphabet = 'ARNDCQEGHILKMFPSTWYV'.split('');
const GAP = -1;

function domainQ(Sx: number[][], pi: number[]): DenseRateMatrix {
    const A = pi.length;
    const Q = new DenseRateMatrix(createDummyAlphabetMapping(ALPHA), pi);
    for (let a = 0; a < A; a++) for (let b = 0; b < A; b++) if (a !== b) Q.setRate(a, b, Sx[a][b] * pi[b]);
    Q.setNegativeDiagonal();
    return Q;
}
function mixDomParamsFromModel(model: typeof ORACLE.model): MixDomParams {
    const domains: MixDomDomain[] = [];
    for (let d = 0; d < model.n_dom; d++) {
        domains.push({
            insRate: model.dom_ins[d], delRate: model.dom_del[d],
            rateMatrix: domainQ(model.S_exch[d], model.pi[d]),
            extMatrix: model.ext_matrix[d], fragDist: model.frag_weights[d],
        });
    }
    return { kappaMain: model.kappa_main, domDist: model.dom_weights, domains };
}
function historyFromFixture(fx: typeof ORACLE.fixtures[number]): History {
    const rowMap = new Map<string, string>();
    for (const [name, seq] of Object.entries(fx.leaf_seqs)) {
        rowMap.set(name, (seq as number[]).map((r) => (r === GAP ? '-' : ALPHA[r])).join(''));
    }
    for (const [name, pres] of Object.entries(fx.presence)) {
        if (name in fx.leaf_seqs) continue;
        rowMap.set(name, (pres as number[]).map((x) => (x === 1 ? '*' : '-')).join(''));
    }
    return parseTreeAndMSA(fx.newick, rowMap as never, ALPHA).history;
}

describe('MixDom segmentation forward-backward (#240b)', () => {
    const params = mixDomParamsFromModel(ORACLE.model);

    for (const fx of ORACLE.fixtures) {
        test(`${fx.name} (L=${fx.L}): FB invariants`, () => {
            const history = historyFromFixture(fx);
            const inp = mixdomPrecompute(BuildMSA(history), history, params);
            const post = mixdomSegmentPosteriors(inp);   // throws if β̄(0)≠logZ
            // logZ matches the standalone forward.
            expect(post.logZ).toBeCloseTo(mixdomForwardDP(inp), 9);
            // Σ_d γ_d(j) = 1 for every column.
            for (let c = 0; c < inp.L; c++) {
                const s = post.gamma[c].reduce((a, b) => a + b, 0);
                expect(s).toBeCloseTo(1, 9);
                for (const g of post.gamma[c]) expect(g).toBeGreaterThanOrEqual(-1e-12);
            }
            // Σ_d E[n^dom_d] = E[D] ≥ 1.
            expect(post.enDom.reduce((a, b) => a + b, 0)).toBeCloseTo(post.eD, 9);
            expect(post.eD).toBeGreaterThanOrEqual(1 - 1e-9);
            expect(post.eD).toBeLessThanOrEqual(inp.L + 1e-9);
        });
    }

    test('brute-force enumeration: γ_d(j) and E[D] match the exact partition posterior', () => {
        // Tiny 2-leaf fixture (L=3) so all (partition, class-labelling)s enumerate cheaply.
        const { history } = parseTreeAndMSA('(A:0.4,B:0.4)R;',
            new Map([['A', 'ARN'], ['B', 'RNA'], ['R', '***']]) as never, ALPHA);
        const inp = mixdomPrecompute(BuildMSA(history), history, params);
        const L = inp.L, ndom = inp.ndom;
        const G = mixdomBlockG(inp);
        const kappa = Math.exp(inp.logKappa), oneMinusK = Math.exp(inp.log1mKappa);
        const nu = inp.logV.map(Math.exp);
        const gOf = (k: number, l: number, d: number) => Math.exp(G[k][l][d]); // block cols k..l (0-idx), class d

        // Enumerate contiguous partitions of [0,L) and all class labellings; accumulate exact posteriors.
        let Z = 0;
        const gamma = Array.from({ length: L }, () => new Array<number>(ndom).fill(0));
        let eD = 0;
        const enDom = new Array<number>(ndom).fill(0);
        // recursively choose block boundaries from `start`
        const blocksAcc: Array<[number, number]> = [];
        function recurse(start: number) {
            if (start === L) {
                // assign every block a class: iterate the ndom^B labellings.
                const B = blocksAcc.length;
                const idx = new Array<number>(B).fill(0);
                while (true) {
                    let w = oneMinusK * Math.pow(kappa, B);
                    for (let b = 0; b < B; b++) { const [s, e] = blocksAcc[b]; w *= nu[idx[b]] * gOf(s, e, idx[b]); }
                    if (w > 0) {
                        Z += w; eD += w * B;
                        for (let b = 0; b < B; b++) {
                            const [s, e] = blocksAcc[b], d = idx[b];
                            enDom[d] += w;
                            for (let c = s; c <= e; c++) gamma[c][d] += w;
                        }
                    }
                    // increment the mixed-radix class index
                    let p = 0; for (; p < B; p++) { if (++idx[p] < ndom) break; idx[p] = 0; }
                    if (p === B) break;
                }
                return;
            }
            for (let end = start; end < L; end++) { blocksAcc.push([start, end]); recurse(end + 1); blocksAcc.pop(); }
        }
        recurse(0);
        // normalize
        eD /= Z; for (let d = 0; d < ndom; d++) enDom[d] /= Z;
        for (let c = 0; c < L; c++) for (let d = 0; d < ndom; d++) gamma[c][d] /= Z;

        const post = mixdomSegmentPosteriors(inp);
        expect(post.logZ).toBeCloseTo(Math.log(Z), 8);
        expect(post.eD).toBeCloseTo(eD, 8);
        for (let d = 0; d < ndom; d++) expect(post.enDom[d]).toBeCloseTo(enDom[d], 8);
        for (let c = 0; c < L; c++) for (let d = 0; d < ndom; d++) expect(post.gamma[c][d]).toBeCloseTo(gamma[c][d], 8);
    });

    test('per-domain HR E-step reduces to single-class holmesRubinEStep when γ is concentrated', () => {
        const fx = ORACLE.fixtures[0];
        const history = historyFromFixture(fx);
        const msa = BuildMSA(history);
        const domainQs = params.domains.map((d) => d.rateMatrix);
        // All responsibility on domain 0 ⇒ domain 0's stats = single-class HR under Q_0; others = 0.
        const gammaOn0 = msa.map(() => params.domains.map((_, d) => (d === 0 ? 1 : 0)));
        const { perDomain, domainMass } = holmesRubinMixDomEStep(history, msa, domainQs, gammaOn0);
        const ref = holmesRubinEStep(history, domainQs[0]);
        const A = ref.Ti.length;
        for (let i = 0; i < A; i++) {
            expect(perDomain[0].Ti[i]).toBeCloseTo(ref.Ti[i], 9);
            expect(perDomain[0].rootOcc[i]).toBeCloseTo(ref.rootOcc[i], 9);
            for (let j = 0; j < A; j++) expect(perDomain[0].Nij[i][j]).toBeCloseTo(ref.Nij[i][j], 9);
        }
        // domains 1,2 get zero weight ⇒ zero stats.
        for (let d = 1; d < params.domains.length; d++) {
            expect(domainMass[d]).toBe(0);
            for (let i = 0; i < A; i++) expect(perDomain[d].Ti[i]).toBe(0);
        }
        expect(domainMass[0]).toBeGreaterThan(0);
    });

    test('mixDomParamsFromSlots: absent ⇒ identity; perturbing a slot moves the likelihood', () => {
        const fx = ORACLE.fixtures[0];
        const history = historyFromFixture(fx);
        const A = params.domains[0].rateMatrix.getSize();
        const ndom = params.domains.length;
        const z0 = mixdomForwardLogZ(history, params);

        // Absent / empty extra ⇒ same object (fixed-parameter target bit-identical).
        expect(mixDomParamsFromSlots(params, undefined)).toBe(params);
        expect(mixDomParamsFromSlots(params, new Map())).toBe(params);

        const slot = (value: number[]): StateSlot => ({ kind: 'RealArray', value } as StateSlot);

        // Indel slot: halve every domain's λ,μ ⇒ forward changes.
        const indel: number[] = [];
        for (const d of params.domains) { indel.push(d.insRate * 0.5, d.delRate * 0.5); }
        const zIndel = mixdomForwardLogZ(history, mixDomParamsFromSlots(params, new Map([[MIXDOM_SLOT_INDEL, slot(indel)]])));
        expect(Math.abs(zIndel - z0)).toBeGreaterThan(1e-6);

        // κ_main slot ⇒ forward changes.
        const zKap = mixdomForwardLogZ(history, mixDomParamsFromSlots(params, new Map([[MIXDOM_SLOT_KAPPA, slot([params.kappaMain * 0.5])]])));
        expect(Math.abs(zKap - z0)).toBeGreaterThan(1e-6);

        // ν slot ⇒ forward changes (skew the domain distribution).
        const nu = params.domDist.map((_, d) => (d === 0 ? 0.8 : 0.2 / (ndom - 1)));
        const zNu = mixdomForwardLogZ(history, mixDomParamsFromSlots(params, new Map([[MIXDOM_SLOT_NU, slot(nu)]])));
        expect(Math.abs(zNu - z0)).toBeGreaterThan(1e-6);

        // Frequencies slot ⇒ forward changes (perturb domain 0's π, keep others at base).
        const freq: number[] = [];
        for (let d = 0; d < ndom; d++) {
            const pi = [...params.domains[d].rateMatrix.getEqmProbs()];
            if (d === 0) { pi[0] *= 1.5; const s = pi.reduce((a, b) => a + b, 0); for (let a = 0; a < A; a++) pi[a] /= s; }
            freq.push(...pi);
        }
        const zFreq = mixdomForwardLogZ(history, mixDomParamsFromSlots(params, new Map([[MIXDOM_SLOT_FREQ, slot(freq)]])));
        expect(Math.abs(zFreq - z0)).toBeGreaterThan(1e-6);

        // Round-trip: feeding back the base (π, S) via slots reproduces the base forward (extractExchFlat
        // + buildGtrRateMatrix is the identity on a RAW reversible Q).
        const baseFreq: number[] = [], baseExch: number[] = [];
        const nExch = (A * (A - 1)) / 2;
        for (let d = 0; d < ndom; d++) {
            const dense = params.domains[d].rateMatrix, pi = dense.getEqmProbs(), M = dense.getMatrix();
            baseFreq.push(...pi);
            for (let a = 0; a < A; a++) for (let b = a + 1; b < A; b++) baseExch.push((M.get([a, b]) as number) / pi[b]);
        }
        expect(baseExch.length).toBe(ndom * nExch);
        const zRound = mixdomForwardLogZ(history, mixDomParamsFromSlots(params,
            new Map([[MIXDOM_SLOT_FREQ, slot(baseFreq)], [MIXDOM_SLOT_EXCH, slot(baseExch)]])));
        expect(zRound).toBeCloseTo(z0, 8);
    });
});

// ===========================================================================
// #240c — the parameter-training operators (mixdomTrainTarget).  Unit level:
// term wiring + each operator proposes valid, in-bounds state with a finite
// proposal ratio and leaves the slots it does not own untouched; the indel
// slides have their exact transform Jacobian.  Detailed-balance is validated
// separately (#240d joint-(params,partition) gate).  Mirrors
// substmodels-cmixture-ops.test.ts.
// ===========================================================================

describe('MixDom parameter training (#240c): mixdomTrainTarget', () => {
    const params = mixDomParamsFromModel(ORACLE.model);
    // The base TKF92 model defining the ψ path proposal (any proper TKF92; here the dominant domain).
    const baseParams: TKF92Params = {
        sub: params.domains[0].rateMatrix,
        indel: { lambda: params.domains[0].insRate, mu: params.domains[0].delRate, r: 0.5 },
    } as never;
    const ndom = params.domains.length;
    const A = params.domains[0].rateMatrix.getSize();
    const P = MIXDOM_INDEL_PER_DOMAIN;
    const fx = ORACLE.fixtures[0];
    const history = historyFromFixture(fx);
    const mkRng = (s0: number) => { let s = s0; return () => { s = (s * 1103515245 + 12345) & 0x7fffffff; return s / 0x7fffffff; }; };

    const seedState = (rng: () => number): ChainState => {
        const term = mixdomTrainTarget(params, baseParams);
        return { history, extra: term.sampleInitial!(rng, { history, extra: new Map<string, StateSlot>() }) };
    };

    test('sampleInitial seeds the ordering + five mixdom.* slots; values round-trip to the base model', () => {
        const term = mixdomTrainTarget(params, baseParams);
        const extra = term.sampleInitial!(mkRng(1), { history, extra: new Map<string, StateSlot>() });
        expect(extra.has('indel.ordering')).toBe(true);
        expect((extra.get(MIXDOM_SLOT_FREQ)!.value as number[]).length).toBe(ndom * A);
        expect((extra.get(MIXDOM_SLOT_EXCH)!.value as number[]).length).toBe(ndom * (A * (A - 1)) / 2);
        expect((extra.get(MIXDOM_SLOT_INDEL)!.value as number[]).length).toBe(ndom * P);
        expect((extra.get(MIXDOM_SLOT_KAPPA)!.value as number[]).length).toBe(1);
        expect((extra.get(MIXDOM_SLOT_NU)!.value as number[]).length).toBe(ndom);
        // The seeded slots fold back to the base model (forward unchanged).
        const z0 = mixdomForwardLogZ(history, params);
        expect(mixdomForwardLogZ(history, mixDomParamsFromSlots(params, extra))).toBeCloseTo(z0, 8);
    });

    test('the six operators are present with the documented default weights', () => {
        const ops = mixdomTrainTarget(params, baseParams).operators!;
        const names = ops.map((o) => o.name);
        for (const n of ['mixdomFreqGibbs', 'mixdomExchGibbs', 'mixdomIndelKappaSlide', 'mixdomIndelRateScale', 'mixdomNuGibbs', 'mixdomKappaMainGibbs']) {
            expect(names).toContain(n);
        }
        expect(names).toContain('resampleOrdering');     // inherited ψ operator
        // weight-0 omits an operator.
        const noExch = mixdomTrainTarget(params, baseParams, { weightExch: 0 }).operators!.map((o) => o.name);
        expect(noExch).not.toContain('mixdomExchGibbs');
    });

    test('logProb: finite at seed; non-flat priors (κ_main/exch/indel) move it, flat ones (freq/ν Dir(1)) do not; κ_d≥1 ⇒ −∞', () => {
        const term = mixdomTrainTarget(params, baseParams);
        const extra = term.sampleInitial!(mkRng(2), { history, extra: new Map<string, StateSlot>() });
        const lp0 = term.logProb!({ history, extra });
        expect(Number.isFinite(lp0)).toBe(true);
        const patch = (name: string, value: number[]) => {
            const e = new Map(extra); e.set(name, { kind: 'RealArray', value });
            return term.logProb!({ history, extra: e });
        };
        // κ_main ~ Beta(2,2) — non-flat ⇒ a perturbation moves logProb.
        const kap = extra.get(MIXDOM_SLOT_KAPPA)!.value as number[];
        expect(patch(MIXDOM_SLOT_KAPPA, [kap[0] * 0.5])).not.toBeCloseTo(lp0, 6);
        // Exchangeabilities ~ Gamma(1,1) — non-flat ⇒ scaling them moves logProb.
        const ex = (extra.get(MIXDOM_SLOT_EXCH)!.value as number[]).map((s) => s * 1.7);
        expect(patch(MIXDOM_SLOT_EXCH, ex)).not.toBeCloseTo(lp0, 6);
        // ν ~ Dirichlet(1) — FLAT (uniform on the simplex) ⇒ a skew leaves logProb unchanged.
        const nu = (extra.get(MIXDOM_SLOT_NU)!.value as number[]).map((_, d) => (d === 0 ? 0.7 : 0.3 / (ndom - 1)));
        expect(patch(MIXDOM_SLOT_NU, nu)).toBeCloseTo(lp0, 6);
        // π^{(d)} ~ Dirichlet(1) — FLAT ⇒ a skew of domain 0's π leaves logProb unchanged.
        const fr = (extra.get(MIXDOM_SLOT_FREQ)!.value as number[]).slice();
        { const pi0 = fr.slice(0, A); pi0[0] *= 1.5; const z = pi0.reduce((a, b) => a + b, 0); for (let a = 0; a < A; a++) fr[a] = pi0[a] / z; }
        expect(patch(MIXDOM_SLOT_FREQ, fr)).toBeCloseTo(lp0, 6);
        // Out-of-bounds indel: set domain 0's λ ≥ μ (κ_0 ≥ 1) ⇒ −∞.
        const ind = (extra.get(MIXDOM_SLOT_INDEL)!.value as number[]).slice();
        ind[0] = ind[1] * 1.5;
        expect(patch(MIXDOM_SLOT_INDEL, ind)).toBe(-Infinity);
    });

    test('mixdomFreqGibbs: each domain π stays a simplex; other slots untouched; finite logHR', () => {
        const term = mixdomTrainTarget(params, baseParams, { freqBlockSize: 3 });
        const rng = mkRng(11);
        const state = { history, extra: term.sampleInitial!(rng, { history, extra: new Map<string, StateSlot>() }) };
        const op = term.operators!.find((o) => o.name === 'mixdomFreqGibbs')!;
        const { proposed, logHR } = op.propose(state, rng);
        expect(Number.isFinite(logHR)).toBe(true);
        const f = proposed.extra.get(MIXDOM_SLOT_FREQ)!.value as number[];
        expect(f.length).toBe(ndom * A);
        for (const v of f) expect(v).toBeGreaterThan(0);
        for (let d = 0; d < ndom; d++) expect(f.slice(d * A, (d + 1) * A).reduce((a, b) => a + b, 0)).toBeCloseTo(1, 9);
        // Only the frequency slot changed.
        for (const name of [MIXDOM_SLOT_EXCH, MIXDOM_SLOT_INDEL, MIXDOM_SLOT_KAPPA, MIXDOM_SLOT_NU]) {
            expect(proposed.extra.get(name)).toBe(state.extra.get(name));
        }
    });

    test('mixdomExchGibbs: exchangeabilities stay positive; other slots untouched; finite logHR', () => {
        const term = mixdomTrainTarget(params, baseParams, { exchBlockSize: 3 });
        const rng = mkRng(23);
        const state = { history, extra: term.sampleInitial!(rng, { history, extra: new Map<string, StateSlot>() }) };
        const op = term.operators!.find((o) => o.name === 'mixdomExchGibbs')!;
        const { proposed, logHR } = op.propose(state, rng);
        expect(Number.isFinite(logHR)).toBe(true);
        const e = proposed.extra.get(MIXDOM_SLOT_EXCH)!.value as number[];
        expect(e.length).toBe(ndom * (A * (A - 1)) / 2);
        for (const v of e) expect(v).toBeGreaterThan(0);
        for (const name of [MIXDOM_SLOT_FREQ, MIXDOM_SLOT_INDEL, MIXDOM_SLOT_KAPPA, MIXDOM_SLOT_NU]) {
            expect(proposed.extra.get(name)).toBe(state.extra.get(name));
        }
    });

    test('mixdomNuGibbs: ν stays a simplex; other slots untouched; finite logHR', () => {
        const term = mixdomTrainTarget(params, baseParams);
        const rng = mkRng(31);
        const state = { history, extra: term.sampleInitial!(rng, { history, extra: new Map<string, StateSlot>() }) };
        const op = term.operators!.find((o) => o.name === 'mixdomNuGibbs')!;
        const { proposed, logHR } = op.propose(state, rng);
        expect(Number.isFinite(logHR)).toBe(true);
        const nu = proposed.extra.get(MIXDOM_SLOT_NU)!.value as number[];
        expect(nu.length).toBe(ndom);
        for (const v of nu) expect(v).toBeGreaterThan(0);
        expect(nu.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 9);
        for (const name of [MIXDOM_SLOT_FREQ, MIXDOM_SLOT_EXCH, MIXDOM_SLOT_INDEL, MIXDOM_SLOT_KAPPA]) {
            expect(proposed.extra.get(name)).toBe(state.extra.get(name));
        }
    });

    test('mixdomKappaMainGibbs: κ_main stays in (0,1); other slots untouched; finite logHR', () => {
        const term = mixdomTrainTarget(params, baseParams);
        const rng = mkRng(43);
        const state = { history, extra: term.sampleInitial!(rng, { history, extra: new Map<string, StateSlot>() }) };
        const op = term.operators!.find((o) => o.name === 'mixdomKappaMainGibbs')!;
        const { proposed, logHR } = op.propose(state, rng);
        expect(Number.isFinite(logHR)).toBe(true);
        const kap = proposed.extra.get(MIXDOM_SLOT_KAPPA)!.value as number[];
        expect(kap.length).toBe(1);
        expect(kap[0]).toBeGreaterThan(0);
        expect(kap[0]).toBeLessThan(1);
        for (const name of [MIXDOM_SLOT_FREQ, MIXDOM_SLOT_EXCH, MIXDOM_SLOT_INDEL, MIXDOM_SLOT_NU]) {
            expect(proposed.extra.get(name)).toBe(state.extra.get(name));
        }
    });

    test('mixdomIndelKappaSlide: κ_d stays in (0,1), exact logit Jacobian; only [λ_d,μ_d] changes', () => {
        const term = mixdomTrainTarget(params, baseParams);
        const rng = mkRng(57);
        const state = seedState(rng);
        const op = term.operators!.find((o) => o.name === 'mixdomIndelKappaSlide')!;
        const before = (state.extra.get(MIXDOM_SLOT_INDEL)!.value as number[]).slice();
        const { proposed, logHR } = op.propose(state, rng);
        const after = proposed.extra.get(MIXDOM_SLOT_INDEL)!.value as number[];
        // Find the changed domain.
        let d = -1; for (let k = 0; k < ndom; k++) if (after[k * P] !== before[k * P] || after[k * P + 1] !== before[k * P + 1]) { d = k; break; }
        expect(d).toBeGreaterThanOrEqual(0);
        const kBefore = before[d * P] / before[d * P + 1], kAfter = after[d * P] / after[d * P + 1];
        expect(kAfter).toBeGreaterThan(0);
        expect(kAfter).toBeLessThan(1);
        expect(after[d * P + 1]).toBeCloseTo(before[d * P + 1], 12);    // μ_d held
        expect(logHR).toBeCloseTo(Math.log((kAfter * (1 - kAfter)) / (kBefore * (1 - kBefore))), 10);
        // Other domains' rates unchanged; other slots untouched.
        for (let k = 0; k < ndom; k++) if (k !== d) { expect(after[k * P]).toBe(before[k * P]); expect(after[k * P + 1]).toBe(before[k * P + 1]); }
        for (const name of [MIXDOM_SLOT_FREQ, MIXDOM_SLOT_EXCH, MIXDOM_SLOT_KAPPA, MIXDOM_SLOT_NU]) {
            expect(proposed.extra.get(name)).toBe(state.extra.get(name));
        }
    });

    test('mixdomIndelRateScale: κ_d preserved, logHR = 2·log s; only [λ_d,μ_d] changes', () => {
        const term = mixdomTrainTarget(params, baseParams);
        const rng = mkRng(67);
        const state = seedState(rng);
        const op = term.operators!.find((o) => o.name === 'mixdomIndelRateScale')!;
        const before = (state.extra.get(MIXDOM_SLOT_INDEL)!.value as number[]).slice();
        const { proposed, logHR } = op.propose(state, rng);
        const after = proposed.extra.get(MIXDOM_SLOT_INDEL)!.value as number[];
        let d = -1; for (let k = 0; k < ndom; k++) if (after[k * P] !== before[k * P]) { d = k; break; }
        expect(d).toBeGreaterThanOrEqual(0);
        const s = after[d * P] / before[d * P];
        expect(after[d * P + 1] / before[d * P + 1]).toBeCloseTo(s, 10);    // λ,μ scaled by the same s ⇒ κ preserved
        expect(after[d * P] / after[d * P + 1]).toBeCloseTo(before[d * P] / before[d * P + 1], 10);
        expect(logHR).toBeCloseTo(2 * Math.log(s), 10);
    });

    test('the freq operator actually moves the target likelihood (override reads the patched slot)', async () => {
        const term = mixdomTrainTarget(params, baseParams);
        const rng = mkRng(71);
        const state = seedState(rng);
        const override = term.likelihoodFactorOverrides!.get('substitution-felsenstein')!;
        const llBefore = await override(history, baseParams, state.extra);
        expect(Number.isFinite(llBefore)).toBe(true);
        const op = term.operators!.find((o) => o.name === 'mixdomFreqGibbs')!;
        const { proposed } = op.propose(state, rng);
        const llAfter = await override(history, baseParams, proposed.extra);
        expect(Math.abs(llAfter - llBefore)).toBeGreaterThan(1e-9);
    });

    test('adapt hooks move step sizes without throwing', () => {
        const ops = mixdomTrainTarget(params, baseParams).operators!;
        for (const op of ops) op.adapt?.({ acceptanceRate: 0.6, iter: 100, isBurnIn: true });
        for (const op of ops) op.adapt?.({ acceptanceRate: 0.1, iter: 200, isBurnIn: true });
        expect(true).toBe(true);
    });
});
