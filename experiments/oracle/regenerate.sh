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
#
# `--pair-sep ":" --pair-delim "{}"` pins the legacy pair-token format
# (`{a:b}:c`).  Boss commit 68dc504 changed the default to JSON-array
# style (`[a,b],c`); evolmoves' TS boss-dp.ts and the Python phylo-ref
# both consume the legacy format, so we lock it in here for stability.
# (The rust-oracle codegen path uses `--pair-json` separately and
# doesn't depend on these raw machines.)
# ---------------------------------------------------------------------

PAIR_FLAGS=(--pair-sep ":" --pair-delim "{}")

echo "# Emitting raw symbolic machines..."

"${BOSS}" --evolmoves-root-unary-id     > "${RAW}/root_unary_id.json"
"${BOSS}" --evolmoves-branch-unary-id   > "${RAW}/branch_unary_id.json"
"${BOSS}" --evolmoves-root-binary-jc    > "${RAW}/root_binary_jc.json"
"${BOSS}" --evolmoves-branch-binary-jc  > "${RAW}/branch_binary_jc.json"
"${BOSS}" --evolmoves-root-dna-jc       > "${RAW}/root_dna_jc.json"
"${BOSS}" --evolmoves-branch-dna-jc     > "${RAW}/branch_dna_jc.json"

# Composition pattern documented at machineboss.org/phylogeny/:
# the root generator is composed (via '=>') with the bracketed
# (branch_transducer + phylo-tree-string) sub-expression.
"${BOSS}" "${PAIR_FLAGS[@]}" --evolmoves-root-unary-id '=>' \
          --begin \
            --evolmoves-branch-unary-id \
            --phylo-tree-string '(A,B);' \
          --end \
        > "${RAW}/tree_AB_unary_id.json"

"${BOSS}" "${PAIR_FLAGS[@]}" --evolmoves-root-binary-jc '=>' \
          --begin \
            --evolmoves-branch-binary-jc \
            --phylo-tree-string '(A,B);' \
          --end \
        > "${RAW}/tree_AB_binary_jc.json"

"${BOSS}" "${PAIR_FLAGS[@]}" --evolmoves-root-dna-jc '=>' \
          --begin \
            --evolmoves-branch-dna-jc \
            --phylo-tree-string '(A,B);' \
          --end \
        > "${RAW}/tree_AB_dna_jc.json"

# 3-leaf machines for multi-leaf constrained-DP testing.
# Tree shape: ((A,B)P, C)R — inner pair (A,B) under P, outer with C.
"${BOSS}" "${PAIR_FLAGS[@]}" --evolmoves-root-binary-jc '=>' \
          --begin \
            --evolmoves-branch-binary-jc \
            --phylo-tree-string '((A,B)P,C)R;' \
          --end \
        > "${RAW}/tree_ABC_binary_jc.json"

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
    # Args: alphabet, case-name, t_A, t_B, lambda, mu, r,
    #       (unary: lenA lenB | otherwise: seqA seqB)
    local alphabet="$1"; shift
    local name="$1"; shift
    local tA="$1"; shift
    local tB="$1"; shift
    local lam="$1"; shift
    local mu="$1"; shift
    local rr="$1"; shift

    local newick="(A:${tA},B:${tB});"
    local params_json
    params_json="$(printf '{"insRate":%s,"delRate":%s,"r":%s,"t[A]":%s,"t[B]":%s}' \
                   "${lam}" "${mu}" "${rr}" "${tA}" "${tB}")"

    local out="${CASES}/marginal_${name}.json"

    # Pick the right pre-baked composed phylo machine for this alphabet.
    local machine
    case "${alphabet}" in
        unary)  machine="${RAW}/tree_AB_unary_id.json"   ;;
        binary) machine="${RAW}/tree_AB_binary_jc.json"  ;;
        dna)    machine="${RAW}/tree_AB_dna_jc.json"     ;;
        *) echo "unknown alphabet: ${alphabet}" >&2; exit 1 ;;
    esac

    if [[ "${alphabet}" == "unary" ]]; then
        local lenA="$1"; shift
        local lenB="$1"; shift
        MACHINE="${machine}" \
        NEWICK="${newick}" \
        PARAMS="${params_json}" \
        ALPHABET="unary" \
        LEN_A="${lenA}" \
        LEN_B="${lenB}" \
        NAME="${name}" \
        BOSSV="${bossv}" \
        OUT="${out}" \
            python3 "$(dirname "$0")/_emit_marginal_2leaf.py"
        local desc="|A|=${lenA},|B|=${lenB}"
    else
        local seqA="$1"; shift
        local seqB="$1"; shift
        MACHINE="${machine}" \
        NEWICK="${newick}" \
        PARAMS="${params_json}" \
        ALPHABET="${alphabet}" \
        SEQ_A="${seqA}" \
        SEQ_B="${seqB}" \
        NAME="${name}" \
        BOSSV="${bossv}" \
        OUT="${out}" \
            python3 "$(dirname "$0")/_emit_marginal_2leaf.py"
        local desc="seqA='${seqA}',seqB='${seqB}'"
    fi

    local logZ; logZ="$(python3 -c 'import json,sys; print(json.load(open("'"${out}"'"))["log_z"])')"
    echo "  ${out}: log Z = ${logZ}  (${desc})"
}

# Two-leaf unary tree, several leaf-length and parameter regimes.
# Naming scheme: AB_unary_<encoded params>_<lenA>x<lenB>
#
# Leaf lengths are kept small (≤ 2 each) to keep alignment-enumeration
# tractable: for (a, b) the count is sum_{k=0..min(a,b)} C(a+b-k,a)*C(a,k)
# which is 3 for (1,1), 13 for (2,2), 51 for (3,3) — fine for a CI bake.

emit_marginal_2leaf unary "lambda010_mu012_r050_tA030_tB040_0x0" 0.3 0.4 0.1 0.12 0.5 0 0
emit_marginal_2leaf unary "lambda010_mu012_r050_tA030_tB040_1x1" 0.3 0.4 0.1 0.12 0.5 1 1
emit_marginal_2leaf unary "lambda010_mu012_r050_tA030_tB040_2x1" 0.3 0.4 0.1 0.12 0.5 2 1
emit_marginal_2leaf unary "lambda010_mu012_r050_tA030_tB040_2x2" 0.3 0.4 0.1 0.12 0.5 2 2
emit_marginal_2leaf unary "lambda020_mu050_r000_tA050_tB100_2x2" 0.5 1.0 0.2 0.5  0.0 2 2  # TKF91
emit_marginal_2leaf unary "lambda005_mu007_r090_tA010_tB010_2x1" 0.1 0.1 0.05 0.07 0.9 2 1

# Binary alphabet (JC, π = [1/2, 1/2]). Leaf-residue strings use
# '0' and '1'.  Cases sweep (a) identical leaves under low indel,
# (b) divergent leaves, (c) one-residue degenerate cases.
emit_marginal_2leaf binary "binary_lam010_mu012_r050_tA030_tB040_00v00"   0.3 0.4 0.1 0.12 0.5 "00" "00"
emit_marginal_2leaf binary "binary_lam010_mu012_r050_tA030_tB040_01v01"   0.3 0.4 0.1 0.12 0.5 "01" "01"
emit_marginal_2leaf binary "binary_lam010_mu012_r050_tA030_tB040_01v10"   0.3 0.4 0.1 0.12 0.5 "01" "10"
emit_marginal_2leaf binary "binary_lam020_mu050_r000_tA050_tB100_01v10"   0.5 1.0 0.2 0.5  0.0 "01" "10"  # TKF91
emit_marginal_2leaf binary "binary_lam010_mu012_r050_tA030_tB040_0v0"     0.3 0.4 0.1 0.12 0.5 "0"  "0"
emit_marginal_2leaf binary "binary_lam010_mu012_r050_tA030_tB040_001v01"  0.3 0.4 0.1 0.12 0.5 "001" "01"

# Length-4 binary cases: D(4,4) = 321 alignments per fixture.  These
# exercise non-trivial gap orderings flanked by matches — the
# constrained DP per partial-order is meaningfully different from the
# brute-force per-alignment enumeration here, so this is what
# stress-tests the block-pruned constrainedForward.
emit_marginal_2leaf binary "binary_lam010_mu012_r050_tA030_tB040_0011v0011" 0.3 0.4 0.1 0.12 0.5 "0011" "0011"
emit_marginal_2leaf binary "binary_lam010_mu012_r050_tA030_tB040_0011v1100" 0.3 0.4 0.1 0.12 0.5 "0011" "1100"
emit_marginal_2leaf binary "binary_lam010_mu012_r050_tA030_tB040_0101v0101" 0.3 0.4 0.1 0.12 0.5 "0101" "0101"
# Asymmetric-r length-4 binary (r ≠ 0.5, asymmetric branch lengths,
# non-identical leaves) — the "older 2-leaf fixtures use r=0.5"
# concern from doc/plans/experimental-plan.md §0.
emit_marginal_2leaf binary "binary_lam008_mu013_r037_tA025_tB055_0011v1010" 0.25 0.55 0.08 0.13 0.37 "0011" "1010"

# Length-6 binary fixtures.  D(6,6) = 8989 total-order alignments,
# C(12,6) = 924 partial-order cells — a 13× expansion over length-4.
# Bake takes ~30s via the in-tree Python phylo-ref.  Used by the
# longer-sequence stationarity test.
emit_marginal_2leaf binary "binary_lam010_mu012_r050_tA030_tB040_010101v010101" 0.3 0.4 0.1 0.12 0.5 "010101" "010101"
emit_marginal_2leaf binary "binary_lam008_mu013_r037_tA025_tB055_001011v110100" 0.25 0.55 0.08 0.13 0.37 "001011" "110100"

# DNA alphabet (JC, uniform π).  Leaf-residue strings use ACGT.
# Keep leaves short — root enumeration is σ^k = 4^k for σ=4, so root
# tail truncation at kMax = lenA + lenB + 30 stays manageable.
emit_marginal_2leaf dna "dna_lam005_mu006_r050_tA020_tB030_AvA"     0.2 0.3 0.05 0.06 0.5 "A"  "A"
emit_marginal_2leaf dna "dna_lam005_mu006_r050_tA020_tB030_ACvAC"   0.2 0.3 0.05 0.06 0.5 "AC" "AC"
emit_marginal_2leaf dna "dna_lam005_mu006_r050_tA020_tB030_ACvAG"   0.2 0.3 0.05 0.06 0.5 "AC" "AG"

# Length-4 DNA cases.  D(4,4) = 321 alignments per fixture, ~3 min
# each to bake.  Exercises the constrained DP with a non-trivial
# substitution alphabet (sum-over-root-residues at each match).
emit_marginal_2leaf dna "dna_lam005_mu006_r050_tA020_tB030_ACGTvACGT" 0.2 0.3 0.05 0.06 0.5 "ACGT" "ACGT"
emit_marginal_2leaf dna "dna_lam005_mu006_r050_tA020_tB030_ACGTvTGCA" 0.2 0.3 0.05 0.06 0.5 "ACGT" "TGCA"
emit_marginal_2leaf dna "dna_lam005_mu006_r050_tA020_tB030_ACCTvAGGT" 0.2 0.3 0.05 0.06 0.5 "ACCT" "AGGT"
# Asymmetric-r length-4 DNA companion (r=0.37 instead of 0.5).
emit_marginal_2leaf dna "dna_lam008_mu013_r037_tA025_tB055_ACGTvGTAC" 0.25 0.55 0.08 0.13 0.37 "ACGT" "GTAC"

# 3-leaf cases for multi-leaf constrained-DP testing.  Tree shape
# `((A,B)P, C)R;`.  Boss --loglike on the 3-leaf 499-state machine
# is ~1s per call, so the leaf lengths are kept very small.
emit_marginal_3leaf () {
    # Args: case-name, tA, tB, tP, tC, lambda, mu, r, seqA, seqB, seqC
    local name="$1"; shift
    local tA="$1"; shift
    local tB="$1"; shift
    local tP="$1"; shift
    local tC="$1"; shift
    local lam="$1"; shift
    local mu="$1"; shift
    local rr="$1"; shift
    local seqA="$1"; shift
    local seqB="$1"; shift
    local seqC="$1"; shift

    local newick="((A:${tA},B:${tB})P:${tP},C:${tC})R;"
    local params_json
    params_json="$(printf \
        '{"insRate":%s,"delRate":%s,"r":%s,"t[A]":%s,"t[B]":%s,"t[P]":%s,"t[C]":%s}' \
        "${lam}" "${mu}" "${rr}" "${tA}" "${tB}" "${tP}" "${tC}")"

    local out="${CASES}/marginal_3leaf_${name}.json"

    MACHINE="${RAW}/tree_ABC_binary_jc.json" \
    NEWICK="${newick}" \
    PARAMS="${params_json}" \
    SEQ_A="${seqA}" \
    SEQ_B="${seqB}" \
    SEQ_C="${seqC}" \
    NAME="${name}" \
    BOSSV="${bossv}" \
    OUT="${out}" \
        python3 "$(dirname "$0")/_emit_marginal_3leaf.py"

    local logZ; logZ="$(python3 -c 'import json,sys; print(json.load(open("'"${out}"'"))["log_z"])')"
    local nA; nA="$(python3 -c 'import json,sys; print(len(json.load(open("'"${out}"'"))["per_alignment"]))')"
    echo "  ${out}: log Z = ${logZ}  (${nA} alignments; A=${seqA} B=${seqB} C=${seqC})"
}

# All four branch lengths and r are deliberately distinct: per-axis
# asymmetry exposes bugs that get masked when, e.g., t[A] == t[B] or
# r == 0.5 makes the per-branch pSinglet symmetric.
# (1, 1, 1) — 13 alignments; smallest non-trivial 3-leaf case.
emit_marginal_3leaf "lam008_mu011_r037_tA025_tB055_tP012_tC080_0v1v0" \
    0.25 0.55 0.12 0.80 0.08 0.11 0.37 "0" "1" "0"
# (2, 1, 1) — exercises gap orderings on leaf A.
emit_marginal_3leaf "lam008_mu011_r037_tA025_tB055_tP012_tC080_01v0v1" \
    0.25 0.55 0.12 0.80 0.08 0.11 0.37 "01" "0" "1"
# (2, 2, 1) — both A and B can have multiple matches with each other,
# while C participates in matches with the AB subtree.
emit_marginal_3leaf "lam008_mu011_r037_tA025_tB055_tP012_tC080_01v10v1" \
    0.25 0.55 0.12 0.80 0.08 0.11 0.37 "01" "10" "1"
# (2, 2, 2) — every leaf is length 2.  409 alignments per fixture
# (~7 min bake at ~1 sec/alignment via boss --loglike); the
# constrained-DP test then exercises a much wider partial-order
# lattice (~50-90 cells) than the (2,2,1) cases (~20 cells).  Two
# fixtures: identical-leaves-but-asymmetric-tree (concentrated
# posterior; tests that the tree-asymmetry shows up in cell weights)
# and divergent-leaves (broad posterior; tests the DP across many
# similar-mass cells).
emit_marginal_3leaf "lam008_mu011_r037_tA025_tB055_tP012_tC080_01v01v01" \
    0.25 0.55 0.12 0.80 0.08 0.11 0.37 "01" "01" "01"
emit_marginal_3leaf "lam008_mu011_r037_tA025_tB055_tP012_tC080_01v10v01" \
    0.25 0.55 0.12 0.80 0.08 0.11 0.37 "01" "10" "01"

echo "# Adding log_z_exact field via Rust codegen oracle..."
# This step requires rust-oracle/regenerate-rust-oracle.sh to have been
# run already, which builds per-topology Forward DP binaries from boss's
# --codegen --rust output.  The --loglike output above used boss's
# lookup-table log-sum-exp (4-decimal noise floor); the codegen uses
# exact `(lo - hi).exp().ln_1p()` (1e-12 noise floor).  Tests pin the
# tighter `log_z_exact` field where available.
if [[ ! -x "rust-oracle/tree_AB_binary_jc/target/release/forward" ]]; then
    echo "  rust-oracle binaries not built; run rust-oracle/regenerate-rust-oracle.sh first" >&2
    echo "  (skipping log_z_exact step; existing fixtures retain their boss --loglike log_z values)" >&2
else
    python3 _emit_log_z_exact.py
fi
echo "# Done. Fixtures under: $(pwd)/fixtures/"
