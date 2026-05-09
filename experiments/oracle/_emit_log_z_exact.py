"""
Add an exact-LSE marginal log-likelihood field (`log_z_exact`) to every
already-baked fixture under fixtures/cases/, computed by piping params
and leaves through the Boss --codegen-rust phylo-DP binary for the
appropriate topology.

The original `log_z` field came from `boss --loglike` (lookup-table LSE,
~4-decimal noise floor); `log_z_exact` uses the codegen's exact
log-sum-exp (~12-decimal noise floor on the kinds of phylo composites
we test against here, per ~/machineboss/docs/rust-codegen.md).  Tests
that need a tight oracle should pin against `log_z_exact`.

Usage (developer-only, after running rust-oracle/regenerate-rust-oracle.sh):

    python3 experiments/oracle/_emit_log_z_exact.py
"""

import glob
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
CASES_DIR = os.path.join(ROOT, "fixtures", "cases")
RUST_DIR = os.path.join(ROOT, "rust-oracle")

# Per-alphabet residue-character to u32 mapping consistent with the
# boss codegen's ALPHABET ordering (codegen sorts alphabet alphabetically):
#   binary: '0'=0, '1'=1
#   dna:    'A'=0, 'C'=1, 'G'=2, 'T'=3
#   unary:  any character → 0 (unary alphabet has only one symbol; here
#           the fixture stores 'X' for unary leaves — see _emit_marginal_2leaf.py)
ALPHABET_INDEX = {
    "binary": {"0": 0, "1": 1},
    "dna": {"A": 0, "C": 1, "G": 2, "T": 3},
    "unary": {"X": 0},
}

# Param-name translation: fixture stores `t[X]` but Rust struct is `t_X_`.
def translate_params(params):
    out = {}
    for k, v in params.items():
        if k.startswith("t[") and k.endswith("]"):
            out[f"t_{k[2:-1]}_"] = v
        else:
            out[k] = v
    return out


def topology_for_fixture(case):
    alphabet = case["leaf_alphabet"]
    is_three_leaf = "seq_C" in case
    if is_three_leaf:
        if alphabet != "binary":
            raise ValueError(f"3-leaf fixture with alphabet {alphabet} not supported")
        return "tree_ABC_binary_jc"
    if alphabet == "binary":
        return "tree_AB_binary_jc"
    if alphabet == "dna":
        return "tree_AB_dna_jc"
    if alphabet == "unary":
        return "tree_AB_unary_id"
    raise ValueError(f"unknown alphabet: {alphabet}")


def encode_leaf(seq, alphabet):
    table = ALPHABET_INDEX[alphabet]
    return [table[c] for c in seq]


def call_rust_forward(topology, params, leaves):
    binary = os.path.join(RUST_DIR, topology, "target", "release", "forward")
    if not os.access(binary, os.X_OK):
        raise FileNotFoundError(
            f"rust-oracle binary missing: {binary}. "
            "Run experiments/oracle/rust-oracle/regenerate-rust-oracle.sh first."
        )
    payload = json.dumps({"params": params, "leaves": leaves})
    proc = subprocess.run(
        [binary],
        input=payload,
        capture_output=True,
        text=True,
        check=True,
    )
    return float(proc.stdout.strip())


def update_fixture(path):
    with open(path) as f:
        case = json.load(f)
    topology = topology_for_fixture(case)
    alphabet = case["leaf_alphabet"]

    leaves = []
    if alphabet == "unary":
        leaves.append([0] * case["leaf_lengths"]["A"])
        leaves.append([0] * case["leaf_lengths"]["B"])
    elif "seq_C" in case:
        leaves.append(encode_leaf(case["seq_A"], alphabet))
        leaves.append(encode_leaf(case["seq_B"], alphabet))
        leaves.append(encode_leaf(case["seq_C"], alphabet))
    else:
        leaves.append(encode_leaf(case["seq_A"], alphabet))
        leaves.append(encode_leaf(case["seq_B"], alphabet))

    params = translate_params(case["params"])
    log_z_exact = call_rust_forward(topology, params, leaves)

    case["log_z_exact"] = log_z_exact
    case["log_z_exact_oracle"] = "boss-codegen-rust"
    with open(path, "w") as f:
        json.dump(case, f, indent=2, sort_keys=True)
    return topology, log_z_exact


def main():
    paths = sorted(glob.glob(os.path.join(CASES_DIR, "marginal_*.json")))
    if not paths:
        print(f"no fixtures under {CASES_DIR}", file=sys.stderr)
        sys.exit(1)
    for p in paths:
        topology, log_z = update_fixture(p)
        rel = os.path.relpath(p, ROOT)
        print(f"  {rel}: log_z_exact = {log_z!r}  ({topology})")


if __name__ == "__main__":
    main()
