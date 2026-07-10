#!/usr/bin/env bash
# Launch a command under the WebGPU (node-gpu / Dawn) runtime with the GPU EXPLICITLY requested.
#
#   npm run gpu -- ts/experiments/nn-movetype/composite-train-loop.ts   # a tsx experiment
#   npm run gpu -- ts/cli/evolmoves.ts <args>                            # the CLI
#
# Why this exists: plain `node`/`npx tsx` has NO WebGPU in Node, so runs silently fall back to CPU.
# This sets EVOLMOVES_GPU=1 (so the runtime warns loudly if the GPU still isn't reachable — see
# ts/webgpu/host.ts:warnGpuUnavailable) and execs under `node-gpu`, the Dawn-enabled node wrapper.
set -euo pipefail
export EVOLMOVES_GPU=1
if command -v node-gpu >/dev/null 2>&1; then
    exec node-gpu --import tsx "$@"
else
    echo "[gpu] 'node-gpu' not found on PATH — WebGPU needs the Dawn-enabled node wrapper (see the" >&2
    echo "      lambda-box-node-gpu-setup notes).  Falling back to plain tsx (CPU); the loud" >&2
    echo "      GPU-unavailable warning will fire so you know it's not on the GPU." >&2
    exec npx tsx "$@"
fi
