#!/usr/bin/env bash
# Regenerate Machine Boss oracle fixtures.
#
# This script is the ONLY part of the oracle harness that depends on
# Machine Boss being installed. It writes JSON fixtures into
# experiments/oracle/fixtures/{raw,cases}/ that the boss-free test
# suite (ts/__tests__/oracle.test.ts) consumes.
#
# Run from the repository root:
#
#   BOSS=/path/to/boss ./experiments/oracle/regenerate.sh
#
# or, if `boss` is on PATH:
#
#   ./experiments/oracle/regenerate.sh
#
# The fixture set is intentionally small — these are reference oracles,
# not benchmarks. Add a new case by appending a section below.

set -euo pipefail

BOSS="${BOSS:-$(command -v boss || true)}"
if [[ -z "${BOSS}" || ! -x "${BOSS}" ]]; then
    echo "ERROR: boss binary not found." >&2
    echo "  Set BOSS=/path/to/boss or put 'boss' on PATH." >&2
    echo "  See scripts/install_machineboss.sh (forthcoming)." >&2
    exit 1
fi

cd "$(dirname "$0")"
RAW=fixtures/raw
CASES=fixtures/cases
mkdir -p "${RAW}" "${CASES}"

boss_dir="$(dirname "$(dirname "${BOSS}")")"
bossv="unknown"
if [[ -d "${boss_dir}/.git" ]]; then
    bossv="$(git -C "${boss_dir}" rev-parse --short HEAD 2>/dev/null || echo unknown)"
fi
echo "# Using boss: ${BOSS} (commit ${bossv})"

# ---------------------------------------------------------------------
# Raw machines (symbolic, no parameters bound). These are checked
# against evolmoves' machine constructions as state-set / transition
# structure tests.
# ---------------------------------------------------------------------

echo "# Emitting raw symbolic machines..."

"${BOSS}" --tkf92-root-unary-id    > "${RAW}/root_unary_id.json"
"${BOSS}" --tkf92-branch-unary-id  > "${RAW}/branch_unary_id.json"

# Composition pattern documented at machineboss.org/phylogeny/:
# the root generator is composed (via '=>') with the bracketed
# (branch_transducer + phylo-tree-string) sub-expression.
"${BOSS}" --tkf92-root-unary-id '=>' \
          --begin \
            --tkf92-branch-unary-id \
            --phylo-tree-string '(A,B);' \
          --end \
        > "${RAW}/tree_AB_unary_id.json"

# ---------------------------------------------------------------------
# Numerical cases. For each (newick, params, leaf_lengths) we enumerate
# every pair-token alignment consistent with the leaves and run
# `boss --loglike` on each one; we then logSumExp the per-alignment
# log-probs to get the marginal log P(leaves | tree, params).
#
# This is the marginal-over-alignments quantity that evolmoves'
# joint pair HMM Forward (TKF92JointPairHMM at t = t_A + t_B for a
# 2-leaf tree, by reversibility) must reproduce.
# ---------------------------------------------------------------------

echo "# Emitting marginal-likelihood cases..."

emit_marginal_2leaf () {
    # Args: case-name, t_A, t_B, lambda, mu, r, |seq_A|, |seq_B|
    local name="$1"; shift
    local tA="$1"; shift
    local tB="$1"; shift
    local lam="$1"; shift
    local mu="$1"; shift
    local rr="$1"; shift
    local lenA="$1"; shift
    local lenB="$1"; shift

    local newick="(A:${tA},B:${tB});"
    local params_json
    params_json="$(printf '{"insRate":%s,"delRate":%s,"r":%s,"t[A]":%s,"t[B]":%s}' \
                   "${lam}" "${mu}" "${rr}" "${tA}" "${tB}")"

    local out="${CASES}/marginal_${name}.json"

    # Per-alignment log-probs go through boss; marginal is the
    # logSumExp over alignments. We build one Python invocation that
    # enumerates alignments, calls boss for each, and emits the
    # finished JSON fixture.
    BOSS_BIN="${BOSS}" \
    NEWICK="${newick}" \
    PARAMS="${params_json}" \
    LEN_A="${lenA}" \
    LEN_B="${lenB}" \
    NAME="${name}" \
    BOSSV="${bossv}" \
    OUT="${out}" \
        python3 "$(dirname "$0")/_emit_marginal_2leaf.py"

    local logZ; logZ="$(python3 -c 'import json,sys; print(json.load(open("'"${out}"'"))["log_z"])')"
    echo "  ${out}: log Z = ${logZ}  (alignments enumerated for |A|=${lenA},|B|=${lenB})"
}

# Two-leaf unary tree, several leaf-length and parameter regimes.
# Naming scheme: AB_unary_<encoded params>_<lenA>x<lenB>
#
# Leaf lengths are kept small (≤ 2 each) to keep alignment-enumeration
# tractable: for (a, b) the count is sum_{k=0..min(a,b)} C(a+b-k,a)*C(a,k)
# which is 3 for (1,1), 13 for (2,2), 51 for (3,3) — fine for a CI bake.

emit_marginal_2leaf "lambda010_mu012_r050_tA030_tB040_0x0" 0.3 0.4 0.1 0.12 0.5 0 0
emit_marginal_2leaf "lambda010_mu012_r050_tA030_tB040_1x1" 0.3 0.4 0.1 0.12 0.5 1 1
emit_marginal_2leaf "lambda010_mu012_r050_tA030_tB040_2x1" 0.3 0.4 0.1 0.12 0.5 2 1
emit_marginal_2leaf "lambda010_mu012_r050_tA030_tB040_2x2" 0.3 0.4 0.1 0.12 0.5 2 2
emit_marginal_2leaf "lambda020_mu050_r000_tA050_tB100_2x2" 0.5 1.0 0.2 0.5  0.0 2 2  # TKF91
emit_marginal_2leaf "lambda005_mu007_r090_tA010_tB010_2x1" 0.1 0.1 0.05 0.07 0.9 2 1

echo "# Done. Fixtures under: $(pwd)/fixtures/"
