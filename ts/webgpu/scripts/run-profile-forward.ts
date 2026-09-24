/**
 * Runner for profileForwardThresholds() — calibrates the SMIDE Forward dispatch
 * thresholds (GPU↔CPU, row-scan↔anti-diagonal) on the CURRENT platform and
 * prints a recommendation.  Run once per machine; paste the recommended object
 * into your MCMC config / setForwardThresholds(...).
 *
 * Run:  node-gpu --import tsx ts/webgpu/scripts/run-profile-forward.ts
 *       PROFILE_A=4 node-gpu --import tsx ts/webgpu/scripts/run-profile-forward.ts   # DNA
 *
 * NOT a parity/correctness check (timings vary by run + load) — it is a tool, so
 * it is intentionally NOT part of scripts/test-gpu.sh.
 */
import '../../wasm/node-preload';  // FIRST: WASM loadable under ESM on any Node (ts/wasm/node-preload.ts)
import { profileForwardThresholds } from '../profile-forward';

function fmt(v: number | null): string {
    return v == null ? '       —' : v.toFixed(2).padStart(8);
}
function winner(w: number | null, r: number | null, a: number | null): string {
    const cands: Array<[string, number]> = [];
    if (w != null) cands.push(['WASM', w]);
    if (r != null) cands.push(['rowscan', r]);
    if (a != null) cands.push(['antidiag', a]);
    if (!cands.length) return '?';
    cands.sort((p, q) => p[1] - q[1]);
    return cands[0][0];
}

async function main(): Promise<void> {
    const A = Number(process.env.PROFILE_A ?? 20);
    console.log(`Profiling SMIDE Forward backends (alphabet A=${A})...\n`);
    const res = await profileForwardThresholds({ alphabetSize: A });
    if (!res) { console.log('SKIP: no WebGPU adapter available'); return; }

    console.log('geoMean   WASM(ms)  rowscan   antidiag  winner');
    console.log('-------   --------  --------  --------  ------');
    for (const r of res.rows) {
        console.log(`${String(r.geoMean).padStart(7)}  ${fmt(r.wasmMs)}  ${fmt(r.rowscanMs)}  ${fmt(r.antidiagMs)}  ${winner(r.wasmMs, r.rowscanMs, r.antidiagMs)}`);
    }
    console.log('');
    console.log(`Device maxStorageBufferBindingSize: ${res.deviceMaxStorageBytes ?? '?'} bytes`);
    if (res.suggestedGpuCellLimit != null) {
        console.log(`  ⇒ suggested gpuQuadraticCellLimit ≈ ${res.suggestedGpuCellLimit} cells (~√ ${Math.floor(Math.sqrt(res.suggestedGpuCellLimit))} per axis)`);
    }
    console.log('');
    console.log('Recommended thresholds (apply via setForwardThresholds or MCMC config):');
    console.log('  ' + JSON.stringify(res.recommended));
    console.log('  (CPU↔GPU is policy-driven now — gpuPolicy, not a length cutoff.)');
}

main()
    .then(() => process.exit(0))
    .catch((e) => { console.error('FAIL: unhandled exception:', e); process.exit(1); });
