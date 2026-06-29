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
    mixDomParamsFromSlots, MIXDOM_SLOT_FREQ, MIXDOM_SLOT_EXCH, MIXDOM_SLOT_INDEL, MIXDOM_SLOT_KAPPA, MIXDOM_SLOT_NU,
    MixDomParams, MixDomDomain,
} from '../substmodels/mixdom';
import { holmesRubinMixDomEStep, holmesRubinEStep } from '../substmodels/holmes-rubin';
import { StateSlot } from '../priors';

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
