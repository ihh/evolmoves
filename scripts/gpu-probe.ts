/**
 * GPU doctor: probe whether WebGPU is actually reachable in this runtime, and say how to fix it if not.
 * Run via `npm run gpu:check` (which execs this under the node-gpu wrapper with EVOLMOVES_GPU=1).
 */
import { tryGetHost } from '../ts/webgpu/host';

(async () => {
    /* eslint-disable no-console */
    const host = await tryGetHost();
    if (host) {
        const label = (host.device as unknown as { label?: string }).label ?? '(unnamed)';
        console.log(`[gpu:check] ✓ WebGPU AVAILABLE — device: ${label}`);
        process.exit(0);
    }
    console.log('[gpu:check] ✗ WebGPU UNAVAILABLE.');
    console.log('            You are on CPU/WASM.  To enable the GPU:');
    console.log("            • run via 'npm run gpu -- <cmd>' (this wraps node-gpu), not plain 'npx tsx';");
    console.log('            • ensure the node-gpu / Dawn wrapper is installed (lambda-box-node-gpu-setup).');
    process.exit(1);
    /* eslint-enable no-console */
})();
