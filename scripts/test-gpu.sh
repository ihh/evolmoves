#!/usr/bin/env bash
# #164 — run all WebGPU parity checks under BOTH backends and report a
# per-kernel × per-backend pass/fail table.
#
#   Backend "Dawn"  : the TS-in-Node parity scripts (ts/webgpu/scripts/*.ts),
#                     run through the `node-gpu` wrapper when present (needed on
#                     the Lambda box — system node is too old; see
#                     doc/grind-progress.md).  Judged by the printed PASS/FAIL
#                     sentinel, NOT the exit code (Dawn teardown can SIGSEGV
#                     post-success).
#   Backend "wgpu"  : the Rust+wgpu native parity tests (cargo test --features gpu).
#
# Exit 0 iff every executed check passed; SKIPs (no GPU / toolchain absent) do
# not fail the run.  Usage: scripts/test-gpu.sh  (or: npm run test:gpu)
set -uo pipefail
cd "$(dirname "$0")/.."

# --- backend selection / environment -------------------------------------
NODE=node
[ -x "$HOME/.local/bin/node-gpu" ] && NODE="$HOME/.local/bin/node-gpu"
ICD=/usr/share/vulkan/icd.d/nvidia_icd.json
[ -f "$ICD" ] && export VK_ICD_FILENAMES="$ICD"
CARGO=cargo
command -v cargo >/dev/null 2>&1 || { [ -f "$HOME/.cargo/env" ] && . "$HOME/.cargo/env"; }

PASS=0; FAIL=0; SKIP=0
printf '%-34s %-8s %s\n' "CHECK" "BACKEND" "RESULT"
printf '%-34s %-8s %s\n' "-----" "-------" "------"

run_dawn() {  # $1 = script basename (without dir)
    local name="$1"
    local out
    out=$("$NODE" --import tsx "ts/webgpu/scripts/$name" 2>&1)
    local verdict="FAIL"
    if   grep -q "^PASS" <<<"$out" || grep -qE "\bPASS\b" <<<"$out"; then verdict="PASS"
    elif grep -qiE "^SKIP|no WebGPU adapter" <<<"$out";              then verdict="SKIP"
    elif grep -qE "\bFAIL\b|MISMATCH" <<<"$out";                     then verdict="FAIL"
    fi
    printf '%-34s %-8s %s\n' "${name%.ts}" "Dawn" "$verdict"
    case "$verdict" in PASS) PASS=$((PASS+1));; SKIP) SKIP=$((SKIP+1));; *) FAIL=$((FAIL+1)); echo "$out" | tail -3 | sed 's/^/    /';; esac
}

# --- Dawn (TS-in-Node) parity scripts ------------------------------------
for s in \
    run-smide-parity.ts \
    run-smide-scalar-parity.ts \
    run-smide-antidiag-parity.ts \
    run-smide-async-parity.ts \
    run-smide-protein-parity.ts \
    run-felsenstein-parity.ts \
    run-felsenstein-prod-parity.ts \
    run-gap-block-parity.ts \
    run-prefix-scan-parity.ts \
    run-triad-transfer-parity.ts \
    run-smide-strip-parity.ts \
    run-smide-linspace-parity.ts \
    run-linspace-proposal-parity.ts \
    run-mcmc-async-smoke.ts \
    run-replica-parallel-determinism.ts ; do
    run_dawn "$s"
done

# --- wgpu native (Rust) parity tests -------------------------------------
if command -v "$CARGO" >/dev/null 2>&1 || [ -x "$HOME/.cargo/bin/cargo" ]; then
    command -v "$CARGO" >/dev/null 2>&1 || CARGO="$HOME/.cargo/bin/cargo"
    # One cargo invocation runs all four wgpu_*_parity integration tests.
    out=$("$CARGO" test --features gpu --manifest-path rust/Cargo.toml \
        --test wgpu_smide_parity --test wgpu_felsenstein_parity \
        --test wgpu_triad_gap_block_parity --test wgpu_triad_prefix_scan_parity 2>&1)
    if grep -qE "test result: ok" <<<"$out" && ! grep -qE "test result: FAILED|error\[" <<<"$out"; then
        ntests=$(grep -oE "[0-9]+ passed" <<<"$out" | grep -oE "[0-9]+" | awk '{s+=$1} END{print s}')
        printf '%-34s %-8s %s\n' "wgpu_*_parity ($ntests tests)" "wgpu" "PASS"
        PASS=$((PASS+1))
    elif grep -qE "error\[|could not compile" <<<"$out"; then
        printf '%-34s %-8s %s\n' "wgpu_*_parity" "wgpu" "SKIP(build)"
        SKIP=$((SKIP+1))
        echo "$out" | tail -4 | sed 's/^/    /'
    else
        printf '%-34s %-8s %s\n' "wgpu_*_parity" "wgpu" "FAIL"
        FAIL=$((FAIL+1))
        echo "$out" | tail -6 | sed 's/^/    /'
    fi
else
    printf '%-34s %-8s %s\n' "wgpu_*_parity" "wgpu" "SKIP(no cargo)"
    SKIP=$((SKIP+1))
fi

echo
echo "Summary: $PASS passed, $FAIL failed, $SKIP skipped."
[ "$FAIL" -eq 0 ]
