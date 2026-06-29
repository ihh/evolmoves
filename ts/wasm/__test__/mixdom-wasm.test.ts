/**
 * TS ↔ WASM parity for the MixDom O(L²) partition Forward DP (#239).
 *
 * The DP is split (commit "#239 prep") into `mixdomPrecompute` (shared) + the pure `mixdomForwardDP`
 * (the port unit).  This test feeds the SAME precompute to the TS reference (`mixdomForwardDP`) and
 * the Rust/WASM kernel (`mixdomForwardDPWasmOrNull`), so any disagreement is purely the DP arithmetic
 * — isolating the port from the (unported) Felsenstein/TKF91 precompute.  f64 both sides; tolerance
 * 1e-9 (the repo TS↔WASM convention — `exp`/`ln` differ by ≤1 ULP between JS `Math` and Rust `std`).
 *
 * Fixtures: the d3f1 simulator oracle set (`mixdom-sim-oracle.json`) — 2–4 leaf protein histories
 * with 2–3 domain blocks — scored on their `BuildMSA` column order.  Skips if the WASM artifact is
 * absent (fresh checkout without `npm run build:wasm`).
 */
import * as fs from 'fs';
import * as path from 'path';
import { parseTreeAndMSA, BuildMSA, History } from '../../history';
import { DenseRateMatrix } from '../../submat';
import { createDummyAlphabetMapping, Alphabet } from '../../sequence';
import { mixdomPrecompute, mixdomForwardDP, MixDomParams, MixDomDomain } from '../../substmodels/mixdom';
import { mixdomForwardDPWasmOrNull, mixdomWasmAvailable } from '../mixdom-wasm';

const ORACLE = JSON.parse(fs.readFileSync(
    path.join(__dirname, '..', '..', '__tests__', '__data__', 'mixdom-sim-oracle.json'), 'utf8'));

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

const maybe = mixdomWasmAvailable() ? describe : describe.skip;

maybe('MixDom Forward DP: TS ≡ WASM (f64 parity)', () => {
    const params = mixDomParamsFromModel(ORACLE.model);

    for (const fx of ORACLE.fixtures) {
        test(`${fx.name} (L=${fx.L}): WASM DP matches TS DP`, () => {
            const history = historyFromFixture(fx);
            const inp = mixdomPrecompute(BuildMSA(history), history, params);
            const ts = mixdomForwardDP(inp);
            const wasm = mixdomForwardDPWasmOrNull(inp);
            expect(wasm).not.toBeNull();
            expect(Number.isFinite(ts)).toBe(true);
            expect(Math.abs((wasm as number) - ts)).toBeLessThan(1e-9);
        });
    }

    test('empty alignment (L=0) returns log(1-κ) on both tiers', () => {
        // A degenerate all-gap MSA over a tiny tree exercises the L===0 early return.
        const { history } = parseTreeAndMSA('(A:0.4,B:0.4)R;',
            new Map([['A', '-'], ['B', '-'], ['R', '-']]) as never, ALPHA);
        const inp = mixdomPrecompute(BuildMSA(history), history, params);
        expect(inp.L).toBe(0);
        const ts = mixdomForwardDP(inp);
        const wasm = mixdomForwardDPWasmOrNull(inp);
        expect(wasm).not.toBeNull();
        expect(Math.abs((wasm as number) - ts)).toBeLessThan(1e-12);
        expect(ts).toBeCloseTo(Math.log(1 - params.kappaMain), 12);
    });
});
