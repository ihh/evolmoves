/**
 * Training T3 — the CRUX: does burn autodiff compiled to wasm produce CORRECT gradients for the move-type
 * composite?  `composite_input_grad_seed` returns `∂(Σ dLogits·logits)/∂input`; we FINITE-DIFFERENCE-check it
 * by perturbing the raw input (which TS fully controls).  A correct input gradient validates the whole
 * forward→backward→grad-extraction pipeline in wasm — the SAME engine the trainer (T4) uses for the WEIGHT
 * gradients (params are autodiff leaves exactly like the input), so this is the autodiff-correctness gate the
 * training milestone rests on.
 *
 * The readout MLP's `relu` is non-differentiable at its kinks, so a per-entry central difference is WRONG for
 * any input coordinate whose preactivation straddles a kink (verified: as ε shrinks 1e-2→1e-3 the cosine
 * climbs 0.88→0.996 and the lone bad entry's sign flip resolves — a kink artifact, not a gradient bug). So the
 * gate is the relu-robust pair: (1) COSINE between analytic and FD ≈ 1 (direction), (2) the directional
 * derivative along the gradient ≈ |g|² (magnitude/scale).  (The Mamba block's autodiff is already JAX-parity-
 * verified in selectssm; the composite only adds standard burn Linear/relu/mean-pool.)
 *
 * Requires the wasm build (`npm run build:wasm:mamba`); skips (loud) if absent.
 */
import * as fs from 'fs';
import * as path from 'path';
import { mambaCompositeLogits, mambaCompositeInputGrad, BidirMambaConfig } from '../wasm/mamba-wasm';
import { defaultMoveTypeBlockConfig } from '../nn/movetype/msa-embedding';

const PKG = path.join(__dirname, '..', '..', 'rust-mamba', 'pkg', 'evolmoves_mamba.js');
const NODES = 3, COLS = 4, FEAT = 5, D_MODEL = 8, HID = 6, NC = 3, SEED = 7;
const CFG: BidirMambaConfig = defaultMoveTypeBlockConfig();
const D_LOGITS = Float32Array.from([0.5, -1.0, 0.25]);   // arbitrary fixed upstream gradient

/** A deterministic pseudo-random input (any values exercise the gradient). */
function makeInput(): Float32Array {
    const x = new Float32Array(NODES * COLS * FEAT);
    for (let i = 0; i < x.length; i++) x[i] = ((i * 2654435761) % 1000) / 1000 - 0.5;
    return x;
}

function loss(input: Float32Array): number {
    const logits = mambaCompositeLogits(input, NODES, COLS, FEAT, D_MODEL, HID, NC, CFG, SEED);
    let s = 0; for (let c = 0; c < NC; c++) s += D_LOGITS[c] * logits[c];
    return s;
}

const maybe = fs.existsSync(PKG) ? describe : describe.skip;
if (!fs.existsSync(PKG)) {
    // eslint-disable-next-line no-console
    console.warn('[nn-movetype-composite-backward] SKIP — build the wasm: npm run build:wasm:mamba');
}

maybe('nn/movetype — composite backward (autodiff-in-wasm, T3)', () => {
    it('input gradient matches a finite difference (cosine direction + directional-derivative magnitude)', () => {
        const x = makeInput();
        const g = mambaCompositeInputGrad(x, NODES, COLS, FEAT, D_MODEL, HID, NC, CFG, SEED, D_LOGITS);
        expect(g.length).toBe(x.length);
        expect([...g].every(Number.isFinite)).toBe(true);

        const eps = 1e-3;
        // (1) per-entry FD → cosine similarity with the analytic gradient (relu-kink-robust direction check).
        const fd = new Float32Array(x.length);
        for (let i = 0; i < x.length; i++) {
            const xp = Float32Array.from(x); xp[i] += eps;
            const xm = Float32Array.from(x); xm[i] -= eps;
            fd[i] = (loss(xp) - loss(xm)) / (2 * eps);
        }
        let dot = 0, ng = 0, nf = 0;
        for (let i = 0; i < x.length; i++) { dot += g[i] * fd[i]; ng += g[i] * g[i]; nf += fd[i] * fd[i]; }
        const cos = dot / Math.sqrt(ng * nf);

        // (2) directional derivative along g: (loss(x+ε g) − loss(x−ε g))/(2ε) ≈ g·g = |g|² (scale check).
        const xp = Float32Array.from(x), xm = Float32Array.from(x);
        for (let i = 0; i < x.length; i++) { xp[i] += eps * g[i]; xm[i] -= eps * g[i]; }
        const dirFD = (loss(xp) - loss(xm)) / (2 * eps);
        const gNormSq = ng;
        // eslint-disable-next-line no-console
        console.log(`[composite-backward] cos=${cos.toFixed(5)} dirFD=${dirFD.toExponential(3)} |g|²=${gNormSq.toExponential(3)} rel=${(Math.abs(dirFD - gNormSq) / gNormSq).toExponential(2)}`);

        expect(cos).toBeGreaterThan(0.99);                              // direction
        expect(Math.abs(dirFD - gNormSq) / gNormSq).toBeLessThan(0.1);  // magnitude/scale
        expect(Math.sqrt(gNormSq)).toBeGreaterThan(1e-3);              // non-degenerate
    });
});
