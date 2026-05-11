#!/usr/bin/env bash
# Regenerate the Boss --codegen-rust phylo-DP oracle crates.
#
# Each crate exposes:
#   - `forward(p: &Params, leaves: [&[u32]; NUM_LEAVES]) -> f64`
#     (the exact-LSE Forward marginal log-likelihood)
# plus a small CLI binary `forward` (built from `src/bin/forward.rs`)
# that reads JSON `{"params": {...}, "leaves": [[...], ...]}` from
# stdin and prints `log_z` to stdout.
#
# This is the new high-precision marginal oracle that replaces
# `boss --loglike`'s lookup-table-LSE Forward (~4-decimal noise floor)
# with the codegen's exact `(lo - hi).exp().ln_1p()` form (~12-decimal
# noise floor on the kinds of problems we care about).  See
# ~/machineboss/docs/rust-codegen.md for the codegen design and
# verification levels.
#
# Run from the repository root:
#   BOSS=/path/to/boss ./experiments/oracle/rust-oracle/regenerate-rust-oracle.sh
#
# Outputs (gitignored):
#   experiments/oracle/rust-oracle/<topology>/Cargo.toml
#   experiments/oracle/rust-oracle/<topology>/src/lib.rs   (auto-generated)
#   experiments/oracle/rust-oracle/<topology>/src/bin/forward.rs
#   experiments/oracle/rust-oracle/<topology>/target/release/forward
set -euo pipefail

BOSS="${BOSS:-$(command -v boss || true)}"
if [[ -z "${BOSS}" || ! -x "${BOSS}" ]]; then
    echo "ERROR: boss binary not found." >&2
    echo "  Set BOSS=/path/to/boss or put 'boss' on PATH." >&2
    exit 1
fi
if ! command -v cargo >/dev/null 2>&1; then
    echo "ERROR: cargo not found on PATH." >&2
    echo "  Install rust toolchain: https://rustup.rs/" >&2
    exit 1
fi

cd "$(dirname "$0")"
ROOT="$(pwd)"
TEMPLATE="${ROOT}/forward_template.rs"

codegen_one () {
    # Args: out_dir, root_flag, branch_flag, newick
    local out="$1"; shift
    local root_flag="$1"; shift
    local branch_flag="$1"; shift
    local newick="$1"; shift

    rm -rf "${out}"
    "${BOSS}" \
        --pair-json \
        "${root_flag}" -m \
        --begin "${branch_flag}" \
        --phylo-tree-string "${newick}" \
        --end \
        --codegen "${out}" --rust-phylo-hmm >/dev/null 2>&1

    # Patch in serde derives on Params so the wrapper binary can
    # deserialize it directly from JSON.  The codegen emits this
    # deterministic struct opener; if the format changes upstream the
    # patch will fail loudly rather than silently miscompile.
    if ! grep -q '^pub struct Params {$' "${out}/src/lib.rs"; then
        echo "ERROR: codegen output for ${out} doesn't have the expected Params line." >&2
        exit 1
    fi
    sed -i.bak 's|^pub struct Params {$|#[derive(serde::Deserialize)]\npub struct Params {|' \
        "${out}/src/lib.rs"
    rm -f "${out}/src/lib.rs.bak"

    # Add serde dependencies and the binary entry to Cargo.toml.
    cat >> "${out}/Cargo.toml" <<'EOF'

[dependencies]
serde = { version = "1", features = ["derive"] }
serde_json = "1"

[[bin]]
name = "forward"
path = "src/bin/forward.rs"
EOF

    mkdir -p "${out}/src/bin"
    cp "${TEMPLATE}" "${out}/src/bin/forward.rs"

    echo "  codegen ${out}"
    (cd "${out}" && cargo build --release --quiet 2>&1)
    echo "  built ${out}/target/release/forward"
}

echo "# Codegen rust-oracle crates (boss=${BOSS})..."
codegen_one tree_AB_unary_id   --evolmoves-root-unary-id   --evolmoves-branch-unary-id   '(A,B);'
codegen_one tree_AB_binary_jc  --evolmoves-root-binary-jc  --evolmoves-branch-binary-jc  '(A,B);'
codegen_one tree_AB_dna_jc     --evolmoves-root-dna-jc     --evolmoves-branch-dna-jc     '(A,B);'
codegen_one tree_ABC_binary_jc --evolmoves-root-binary-jc  --evolmoves-branch-binary-jc  '((A,B)P,C)R;'

echo "# Done.  Use experiments/oracle/_emit_log_z_exact.py to refresh fixtures."
