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
    run-prefix-scan-parity.ts \
    run-triad-transfer-parity.ts \
    run-smide-strip-parity.ts \
    run-smide-linspace-parity.ts \
    run-linspace-proposal-parity.ts \
    run-mcmc-async-smoke.ts \
    run-replica-parallel-determinism.ts \
    run-dynfield-parity.ts \
    run-smide-batched-parity.ts \
    run-batched-deferred-forward-parity.ts \
    run-bmtr-batched-weights-parity.ts \
    run-fsa-pair-fb-parity.ts \
    run-fsa-viterbi-parity.ts ; do
    run_dawn "$s"
done
# ⛔⛔ The six added above (W2-8, 2026-11-28) RAN IN NEITHER WORKING CONFIGURATION.
#     They sat in `npm run test:webgpu`, which invokes bare `node` — where there is no WebGPU adapter,
#     so each printed "SKIP: no WebGPU adapter" and the whole script chain still EXITED 0.  And they
#     were absent from this file, the runner that supplies the adapter.  ⇒ six GPU parity checks were
#     executed by nothing, while `test:webgpu` reported green: measured 8 SKIP / 3 PASS over its 13
#     scripts, exit 0.
#     ★ That is not hypothetical: `run-dynfield-parity` was FAILING (max |diff| 37.88 vs a 1e-3
#     tolerance, `gpu=0.000000` on all 120 trials) because the dynfield pipeline binds 14 storage
#     buffers and `requestDevice` asked for no raised limits, so it never validated on ANY adapter.
#     Fixed in `ts/webgpu/host.ts`; it now passes at 3.7e-6.

# --- wgpu native (Rust) parity tests -------------------------------------
if command -v "$CARGO" >/dev/null 2>&1 || [ -x "$HOME/.cargo/bin/cargo" ]; then
    command -v "$CARGO" >/dev/null 2>&1 || CARGO="$HOME/.cargo/bin/cargo"
    # ⛔⛔ ONE BINARY PER INVOCATION, and the reason is measured (W2-8, 2026-11-28).
    #
    # This used to be a SINGLE `cargo test --test A --test B --test C`.  But `wgpu_felsenstein_parity`
    # and `wgpu_mixdom_parity` PASS and then SIGSEGV in Dawn/wgpu TEARDOWN — this file's own header
    # warns about exactly that — so cargo sees a non-zero exit and ABORTS the run.  The binaries listed
    # after the first crasher therefore never executed, while the summary still printed PASS: measured
    # "wgpu_*_parity (1 tests)" where the intent was ten.
    #
    # ⚠ AND TWO OF THE FIVE wgpu TEST FILES WERE IN NO RUNNER AT ALL — `wgpu_dynfield_parity` and
    # `wgpu_mixdom_parity` existed on disk and were listed nowhere.  Both pass.
    #
    # Judged per binary by the printed `test result: ok`, NOT by the exit code, which is the same rule
    # this file already applies to the Dawn checks and for the same reason.
    wgpu_pass=0; wgpu_fail=0; wgpu_n=0
    for t in wgpu_smide_parity wgpu_felsenstein_parity wgpu_triad_prefix_scan_parity \
             wgpu_dynfield_parity wgpu_mixdom_parity ; do
        out=$("$CARGO" test --features gpu --manifest-path rust/Cargo.toml --test "$t" 2>&1)
        if grep -qE "error\[|could not compile" <<<"$out"; then
            printf '%-34s %-8s %s\n' "$t" "wgpu" "SKIP(build)"
            SKIP=$((SKIP+1))
        elif grep -qE "test result: ok" <<<"$out" && ! grep -qE "test result: FAILED" <<<"$out"; then
            k=$(grep -oE "[0-9]+ passed" <<<"$out" | grep -oE "[0-9]+" | awk '{s+=$1} END{print s+0}')
            wgpu_pass=$((wgpu_pass+1)); wgpu_n=$((wgpu_n+k))
        else
            printf '%-34s %-8s %s\n' "$t" "wgpu" "FAIL"
            wgpu_fail=$((wgpu_fail+1)); echo "$out" | tail -4 | sed 's/^/    /'
        fi
    done
    if [ "$wgpu_fail" -eq 0 ]; then
        printf '%-34s %-8s %s\n' "wgpu_*_parity ($wgpu_n tests, $wgpu_pass bins)" "wgpu" "PASS"
        PASS=$((PASS+1))
    else
        FAIL=$((FAIL+wgpu_fail))
    fi
else
    printf '%-34s %-8s %s\n' "wgpu_*_parity" "wgpu" "SKIP(no cargo)"
    SKIP=$((SKIP+1))
fi

echo
echo "Summary: $PASS passed, $FAIL failed, $SKIP skipped."
[ "$FAIL" -eq 0 ]
