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

"${BOSS}" --tkf92-root-unary-id \
          --begin --tkf92-branch-unary-id --end \
          --phylo-tree-string '(A,B);' \
        > "${RAW}/tree_AB_unary_id.json"

# ---------------------------------------------------------------------
# Numerical cases. Each writes a self-contained JSON that the TS test
# can read: { tree, params, leaves, log_Z, boss_command }.
# ---------------------------------------------------------------------

echo "# Emitting numerical cases..."

emit_marginal () {
    local name="$1"
    local newick="$2"
    local params_json="$3"
    local leaves_json="$4"   # JSON for --output-json (named-sequence schema)
    local out="${CASES}/marginal_${name}.json"

    local params_file; params_file="$(mktemp)"
    local leaves_file; leaves_file="$(mktemp)"
    printf '%s' "${params_json}" > "${params_file}"
    printf '%s' "${leaves_json}" > "${leaves_file}"

    # boss --loglike emits a JSON-ish line "[[\"\",NAME,LOGZ]]"
    local loglike_raw
    loglike_raw="$("${BOSS}" --tkf92-root-unary-id \
                             --begin --tkf92-branch-unary-id --end \
                             --phylo-tree-string "${newick}" \
                             --params "${params_file}" \
                             --evaluate \
                             --output-json "${leaves_file}" \
                             --loglike 2>&1 | tail -1)"
    rm -f "${params_file}" "${leaves_file}"

    # Extract the numeric log Z (third element of the inner array).
    local log_z
    log_z="$(printf '%s' "${loglike_raw}" \
            | python3 -c 'import json,sys; d=json.loads(sys.stdin.read()); print(d[0][2])')"

    python3 - "${name}" "${newick}" "${params_json}" "${leaves_json}" "${log_z}" "${bossv}" >"${out}" <<'PY'
import json, sys
name, newick, params_json, leaves_json, log_z, bossv = sys.argv[1:7]
log_z = float(log_z) if log_z not in ('-Infinity','Infinity') else float('-inf' if log_z=='-Infinity' else 'inf')
out = {
    "name": name,
    "newick": newick,
    "params": json.loads(params_json),
    "leaves": json.loads(leaves_json),
    "log_z": log_z,
    "oracle": "machine-boss",
    "oracle_version": bossv,
    "boss_command": (
        "boss --tkf92-root-unary-id --begin --tkf92-branch-unary-id "
        "--end --phylo-tree-string '%s' --params <params> --evaluate "
        "--output-json <leaves> --loglike" % newick
    ),
}
print(json.dumps(out, indent=2, sort_keys=True))
PY
    echo "  ${out}: log Z = ${log_z}"
}

# Two-leaf unary-identity tree, both leaves empty.
emit_marginal \
    "AB_unary_lambda010_mu012_r050_t030_t040_empty" \
    '(A:0.3,B:0.4);' \
    '{"insRate":0.1,"delRate":0.12,"r":0.5,"t[A]":0.3,"t[B]":0.4}' \
    '{"name":"leaves","sequence":[]}'

echo "# Done. Fixtures under: $(pwd)/fixtures/"
