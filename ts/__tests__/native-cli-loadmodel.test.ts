/**
 * loadModel parity — the Rust dense-model-JSON loader (io::load_model_dense_json, exposed via the wasm
 * `engine_load_model_dense`) must reproduce TS `loadModel` (ts/evolbrew/build-run.ts) +
 * `denseRateMatrixFromJSON` (ts/submat.ts) + the #163 unit-rate rescale + the λ/μ/r defaults + the λ<μ
 * adjustment, BIT-FOR-BIT.  Shared infra for the native `-m <dense-model.json>` mcmc path + the
 * posterior-predictive / model-finder subcommands.  TS loadModel reads a file; we feed a synthetic JSON via
 * a string fileResolver and compare (Q row-major, π, λ, μ, r) to the wasm export.
 */
import '../wasm/node-preload';
import { loadModel } from '../evolbrew/build-run';
import { getWasmModuleSync } from '../wasm/wasm-loader';
import { DenseRateMatrix } from '../submat';

const mod = getWasmModuleSync() as unknown as { engine_load_model_dense?: (s: string) => string } | null;

// A full 4x4 DNA subrate block (every off-diagonal cell present) from a flat off-diag spec.
function dnaSubrate(off: Record<string, number>): Record<string, Record<string, number>> {
  const A = ['A', 'C', 'G', 'T'];
  const m: Record<string, Record<string, number>> = {};
  for (const i of A) { m[i] = {}; for (const j of A) if (i !== j) m[i][j] = off[`${i}${j}`] ?? off['*'] ?? 0; }
  return m;
}

describe('loadModel parity: Rust load_model_dense == TS loadModel (Q / π / λ / μ / r)', () => {
  if (!mod || typeof mod.engine_load_model_dense !== 'function') {
    test.skip('WASM engine_load_model_dense unavailable — run `npm run build:wasm`', () => {});
    return;
  }
  // (1) JC69-like: all off-diag = 1/3, π uniform ⇒ expected rate = 1 EXACTLY ⇒ #163 is a NO-OP (Q byte-identical to input).
  // (2) Non-unit-rate asymmetric DNA ⇒ #163 rescales.  (3) indel-rate DEFAULTS (λ=.01, μ=λ·1.1, r=.5).
  // (4) λ≥μ adjustment (insrate .1 ≥ delrate .05 ⇒ μ=λ·1.1).
  const CASES: { label: string; json: unknown }[] = [
    {
      label: 'JC69-like unit-rate (no #163 rescale) + explicit indel',
      json: { alphabet: 'ACGT', subrate: dnaSubrate({ '*': 1 / 3 }), rootprob: { A: 0.25, C: 0.25, G: 0.25, T: 0.25 }, insrate: 0.05, delrate: 0.06, insextprob: 0.4 },
    },
    {
      label: 'non-unit-rate asymmetric (#163 rescale) + delextprob',
      json: { alphabet: 'ACGT', subrate: dnaSubrate({ AC: 0.9, AG: 1.7, AT: 0.4, CA: 0.8, CG: 0.5, CT: 2.1, GA: 1.9, GC: 0.6, GT: 0.3, TA: 0.35, TC: 2.0, TG: 0.25 }), rootprob: { A: 0.3, C: 0.2, G: 0.25, T: 0.25 }, insrate: 0.07, delextprob: 0.33 },
    },
    {
      label: 'indel defaults (no insrate/delrate/insextprob)',
      json: { alphabet: 'ACGT', subrate: dnaSubrate({ '*': 0.5 }), rootprob: { A: 0.1, C: 0.4, G: 0.2, T: 0.3 } },
    },
    {
      label: 'λ≥μ adjustment (insrate 0.1 ≥ delrate 0.05)',
      json: { alphabet: 'ACGT', subrate: dnaSubrate({ '*': 0.25 }), rootprob: { A: 0.25, C: 0.25, G: 0.25, T: 0.25 }, insrate: 0.1, delrate: 0.05, insextprob: 0.5 },
    },
  ];
  for (const c of CASES) {
    test(c.label, () => {
      const jsonText = JSON.stringify(c.json);
      const { params } = loadModel('model.json', () => jsonText);
      const sub = params.sub as DenseRateMatrix;
      const pi = sub.getEqmProbs();
      const M = sub.getMatrix();
      const k = pi.length;
      const qTs: number[] = [];
      for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) qTs.push(M.get([i, j]) as number);

      const out = JSON.parse(mod.engine_load_model_dense!(jsonText)) as { alphabet: string[]; q: number[]; pi: number[]; lambda: number; mu: number; r: number };
      expect(out.alphabet).toEqual(['A', 'C', 'G', 'T']);
      expect(out.q.length).toBe(qTs.length);
      // BIT-identical (same f64 op order): the dense build + the #163 rescale divide + the negative-diagonal sum.
      for (let i = 0; i < qTs.length; i++) expect(out.q[i]).toBe(qTs[i]);
      for (let i = 0; i < k; i++) expect(out.pi[i]).toBe(pi[i]);
      expect(out.lambda).toBe(params.indel.lambda);
      expect(out.mu).toBe(params.indel.mu);
      expect(out.r).toBe(params.indel.r);
    });
  }
});
