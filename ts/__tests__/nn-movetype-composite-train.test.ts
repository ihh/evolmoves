/**
 * Training T2 (flat-weight interchange) + T4 (the training mechanism actually learns).
 *
 * T2 ROUND-TRIP: `composite_forward_flat(composite_init_flat(seed))` must be BIT-IDENTICAL to
 * `composite_forward_seed(seed)` — the flat vector → synthetic-safetensors Store → `load` round-trip is lossless
 * (f32 → LE bytes → f32), so TS can hold/update the weights with no drift.
 *
 * T4 LEARNS: with a planted regression target, Adam on the flat weights (stepped by `composite_grad_flat`, the
 * autodiff engine T3 validated) DRIVES the loss down — i.e. the burn-backward + TS-optimizer loop trains. (The
 * REINFORCE `∂loss/∂logits` is a different upstream gradient wired in T5/T6; here a generic loss proves the
 * MECHANISM.)
 *
 * Requires the wasm build (`npm run build:wasm:mamba`); skips (loud) if absent.
 */
import * as fs from 'fs';
import * as path from 'path';
import {
    mambaCompositeLogits, mambaCompositeInitFlat, mambaCompositeForwardFlat, mambaCompositeGradFlat,
    BidirMambaConfig, CompositeDims,
} from '../wasm/mamba-wasm';
import { defaultMoveTypeBlockConfig } from '../nn/movetype/msa-embedding';

const PKG = path.join(__dirname, '..', '..', 'rust-mamba', 'pkg', 'evolmoves_mamba.js');
const NODES = 3, COLS = 4;
const DIMS: CompositeDims = { featDim: 5, dModel: 8, hidden: 6, nClasses: 3 };
const CFG: BidirMambaConfig = defaultMoveTypeBlockConfig();
const SEED = 11;

function makeInput(): Float32Array {
    const x = new Float32Array(NODES * COLS * DIMS.featDim);
    for (let i = 0; i < x.length; i++) x[i] = ((i * 2654435761) % 1000) / 1000 - 0.5;
    return x;
}

const maybe = fs.existsSync(PKG) ? describe : describe.skip;
if (!fs.existsSync(PKG)) {
    // eslint-disable-next-line no-console
    console.warn('[nn-movetype-composite-train] SKIP — build the wasm: npm run build:wasm:mamba');
}

maybe('nn/movetype — composite training (flat interchange + learning)', () => {
    const x = makeInput();

    it('(T2) forward_flat(init_flat) is bit-identical to forward_seed (lossless round-trip)', () => {
        const flat = mambaCompositeInitFlat(DIMS, CFG, SEED);
        expect(flat.length).toBeGreaterThan(0);
        const viaFlat = mambaCompositeForwardFlat(flat, x, NODES, COLS, DIMS, CFG);
        const viaSeed = mambaCompositeLogits(x, NODES, COLS, DIMS.featDim, DIMS.dModel, DIMS.hidden, DIMS.nClasses, CFG, SEED);
        expect(viaFlat.length).toBe(DIMS.nClasses);
        for (let i = 0; i < viaFlat.length; i++) expect(Object.is(viaFlat[i], viaSeed[i])).toBe(true);
    });

    it('(T4) Adam on the flat weights drives a planted regression loss down (the loop trains)', () => {
        const flat = Float32Array.from(mambaCompositeInitFlat(DIMS, CFG, SEED));
        const target = Float32Array.from([1.0, -1.0, 0.0]);
        const loss = (): number => {
            const lg = mambaCompositeForwardFlat(flat, x, NODES, COLS, DIMS, CFG);
            let s = 0; for (let c = 0; c < DIMS.nClasses; c++) s += (lg[c] - target[c]) ** 2;
            return s;
        };
        const dLogits = (): Float32Array => {
            const lg = mambaCompositeForwardFlat(flat, x, NODES, COLS, DIMS, CFG);
            return Float32Array.from(lg.map((v, c) => 2 * (v - target[c])));   // ∂L/∂logits
        };

        const loss0 = loss();
        // minimal Adam over the flat weights
        const m = new Float64Array(flat.length), v = new Float64Array(flat.length);
        const lr = 0.02, b1 = 0.9, b2 = 0.999, eps = 1e-8;
        const STEPS = 40;
        for (let t = 1; t <= STEPS; t++) {
            const g = mambaCompositeGradFlat(flat, x, NODES, COLS, DIMS, CFG, dLogits());
            for (let i = 0; i < flat.length; i++) {
                m[i] = b1 * m[i] + (1 - b1) * g[i];
                v[i] = b2 * v[i] + (1 - b2) * g[i] * g[i];
                const mh = m[i] / (1 - b1 ** t), vh = v[i] / (1 - b2 ** t);
                flat[i] -= lr * mh / (Math.sqrt(vh) + eps);
            }
        }
        const loss1 = loss();
        // eslint-disable-next-line no-console
        console.log(`[composite-train] loss ${loss0.toFixed(4)} → ${loss1.toFixed(4)} over ${STEPS} Adam steps`);
        expect(loss1).toBeLessThan(loss0 * 0.5);   // substantial decrease ⇒ the training mechanism works
    }, 60000);
});
