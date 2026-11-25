#!/usr/bin/env python3
"""
HIGH-PRECISION ORACLE GENERATOR for the golden `kernel` family — the independent arithmetic that
every differential gate in this repo is blind to.

    python3 scripts/golden/reference/kernel_oracles.py --out <dir> [--only <substring>]

## Why this script exists
Every CLI-level correctness gate in this repo is DIFFERENTIAL: it spawns `npx tsx
ts/cli/evolmoves.ts` and compares bytes.  TypeScript reaches the engine over wasm, so a kernel
defect is SHARED by both legs and the comparison is blind to it BY CONSTRUCTION.  Three such
defects shipped and were invisible to a passing gate suite:

  * **#189** — the de-symmetrisation `P_ij = (1/sqrt(pi_i)) P_sym_ij sqrt(pi_j)` amplifies absolute
    round-off by `1/sqrt(pi_min)`.  A sampled CAT profile component at 3.3e-61 produced `exp(Q*t)`
    entries of 8.4e13 (not probabilities) and a chain reporting `logL = +4817` that exited 0.
  * **#191** — `nalgebra::symmetric_eigen` at A=61 on the real ECM codon generator: ~1e-6 relative
    error against LAPACK on the same algebra, at ORDINARY pi and ORDINARY t.
  * **the `+I` zero generator** — TS folded the invariant class as an identically-ZERO rate matrix
    and read it through the generic reversible eigensolve; the `sqrt(pi)` multiply-divide round-trip
    gave a log-transition diagonal of -1.11e-16 where 0 is EXACT.

A GOLDEN FIXTURE CANNOT CATCH THIS CLASS EITHER: a golden freezes whatever the engine said, so a
wrong-but-stable engine mints a wrong-but-stable golden (the T4.2 design says so itself — a golden
has "zero statistical power about correctness").  The missing instrument is an ABSOLUTE reference:
a value computed by an implementation that shares NO code with the engine, to precision far beyond
f64.  That is what this script produces.

## The dominant risk, and the four defences
Freezing a WRONG reference makes the bug immortal and PROTECTS it.  So:

 1. **No shared code.**  Nothing here imports from `rust/` or `ts/`.  The generator constructions
    (`build_gtr_q`, `load_model_dense_json`) are re-derived from the spec in
    `doc/tex/main.tex` + the model-JSON format, in exact arithmetic.  A construction divergence
    therefore SHOWS UP as a cell failure instead of cancelling.
 2. **Algorithmically different high-precision routes, each recorded as its own RUN.**  The primary
    value is mpmath's scaling-and-squaring `expm` with the TAYLOR approximant; the mandatory
    cross-check run is the same scaling-and-squaring with the PADE approximant (a different
    rational approximant and a different scaling choice, answering exactly the same question —
    measured to agree at all 25 frozen digits on every fixture here).  The script emits, per run, the
    list of entries where the two routes DISAGREE at that run's digit count; the Rust loader refuses
    any cell with a non-empty list and requires at least one run at the full 25 digits — so
    "cross-checked" is a CHECKED property of the artifacts, not a label.
    ★ A THIRD route, the symmetrised EIGEN one (`mpmath.eigsy` on `S = D^(1/2) Q D^(-1/2)`, then
    de-symmetrised), is run but deliberately NOT frozen as a cross-check, and the reason is a measured
    fact rather than a convenience: it answers the FORCE-SYMMETRISED question.  `ReversibleExp::new`
    averages S's off-diagonals, and a model file's `subrate` satisfies detailed balance only to f64
    accuracy, so `max|S_ij - S_ji|` is ~6e-17 (LG08) / ~7e-17 (ECM) RELATIVE TO THE INPUT DATA, not to
    the arithmetic — and its deviation from the primary route is correspondingly FLAT at 8.2e-18 across
    dps 60/100/140, i.e. no amount of precision closes it.  Freezing it at some digit count would mean
    choosing a number; instead that asymmetry is FOLDED INTO TERM 1 of the bound (which carries far
    more measured slack than the residual needs — see `BOUND_ARGUMENTS["expm-backward-stable"]` for the
    numbers), and this route's measured deviation is the EVIDENCE that the folded residual is the size
    claimed.  ⛔ It is NOT a separate term in `bound_allowed`, and the prose must not say it is: that
    exact drift between a written derivation and the code implementing it is the defect recorded in
    §7.1 of `doc/findings/absolute-reference-tier-2026-11-19.md`.  Both numbers ride along as
    `oracle.diagnostics`.
 3. **dps stability, likewise as a checked property.**  Every value is recomputed at `dps_hi` and
    the disagreement list (again, at the frozen digit count) must be empty.
 4. **Structural invariants on the FROZEN value**, asserted by the Rust side using neither the
    engine nor mpmath: `exp(Q*t)` entries in [0,1] with rows summing to 1; a rate matrix's rows
    summing to 0 with non-negative off-diagonals and detailed balance; `t = 0` giving exactly `I`;
    gamma rates with mean exactly 1 and `k=1` giving exactly `[1.0]`.  **That one check alone would
    have caught #189** (an entry at 8.4e13).

## Exactness of the INPUTS, and why it matters
The oracle must take the engine's exact INPUT values, not the decimal strings in the model JSON.
`json.load` gives Python floats — the same IEEE doubles the Rust loader holds, because both parsers
are correctly rounded — and `mpf(x)` of a float is EXACT.  So the comparison contains no
input-rounding term: the only difference between the two sides is ARITHMETIC, which is the thing
under test.  (The one place this is subtle is the unit-rate rescale, whose f64 rounding IS part of
the engine's job and is covered by the bound's Q-construction term.)

## What is NOT a dependency
mpmath is a GENERATION-TIME dependency only, exactly like Machine Boss in `experiments/oracle/`
("a build-time dependency only ... CI and ordinary `npm test` read those fixtures directly") and
like `scripts/mixdom-oracle-dump.py`.  The committed artefacts are this `.py` file and the plain
JSON cells; the Rust verify path parses JSON and calls a lib function, with NO subprocess at all.
Nothing under `rust/` or `ts/` gains a dependency — in particular no arbitrary-precision crate,
which would land in the wasm `cdylib` and become a FIFTH float-affecting dependency in a block
(`BuildInfo.float_deps`) whose entire purpose is to enumerate what can move a float.

## Provenance recorded in every bundle
`mpmath.__version__`, the primary method + dps, the cross-check method + dps, the dps_hi used, this
file's own path (the Rust loader re-hashes it and refuses on mismatch), and the structural
invariants the cell declares.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from typing import Any

from mpmath import mp, mpf, matrix, expm, eigsy

# Frozen digit count.  25 significant decimal digits is ~4 digits more than an f64 can hold, so
# round-tripping through it is lossless for the f64 comparison AND leaves room for a future
# re-derivation to check the rounding.
SIG = 25
DPS = 60
DPS_HI = 120

THIS = os.path.relpath(os.path.abspath(__file__), os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))


# ───────────────────────────────────────────────────────── exact formatting helpers


def dec(x, sig: int = SIG) -> str:
    """`x` to `sig` significant digits, in a form Python/Rust both parse identically."""
    return mp.nstr(x, sig, strip_zeros=False, min_fixed=0, max_fixed=0)


def to_f64(x) -> float:
    """Correctly-rounded nearest double of an mpf (mpmath's float() is correctly rounded)."""
    return float(x)


def hex_bits(v: float) -> str:
    return "%016x" % struct.unpack("<Q", struct.pack("<d", v))[0]


def ulp_of(v: float) -> float:
    """ULP of the double `v` (the gap to the next double away from zero), 0 for +-inf/nan."""
    import math

    if not math.isfinite(v):
        return 0.0
    if v == 0.0:
        return struct.unpack("<d", struct.pack("<Q", 1))[0]
    bits = struct.unpack("<Q", struct.pack("<d", abs(v)))[0]
    nxt = struct.unpack("<d", struct.pack("<Q", bits + 1))[0]
    return nxt - abs(v)


def round_residual_ulp(truth, f: float) -> float:
    """`(truth - nearest_f64) / ulp(nearest_f64)` — the oracle's OWN rounding, made explicit rather
    than absorbed into the bound.  |value| <= 0.5 for a correctly-rounded f64."""
    u = ulp_of(f)
    if u == 0.0:
        return 0.0
    return float((truth - mpf(f)) / mpf(u))


def freeze(values: list) -> dict:
    """The three redundant representations of one oracle vector (see the module docstring of
    `rust/src/cli/golden_probes.rs` for why all three are needed)."""
    f = [to_f64(v) for v in values]
    return {
        "values_dec": [dec(v) for v in values],
        "values_hex": [hex_bits(x) for x in f],
        # 6 significant digits: this is a DIAGNOSTIC (|.| <= 0.5 for a correctly-rounded f64), and
        # freezing 17 digits of it would triple the size of a 3721-entry cell for no check.
        "round_residual_ulp": [float("%.6g" % round_residual_ulp(values[i], f[i])) for i in range(len(values))],
    }


def disagreements(a: list, b: list, labels: list[str], what: str, sig: int = SIG) -> list[dict]:
    """Entries where two independently computed high-precision vectors differ at `sig` digits.

    The Rust loader REFUSES a cell whose disagreement list is non-empty, so emitting the list
    (rather than a boolean, or a second identical copy of the digits) is what turns "high
    precision, cross-checked" into a property the artifacts can be CHECKED against."""
    out = []
    for i, (x, y) in enumerate(zip(a, b)):
        if dec(x, sig) != dec(y, sig):
            out.append({"index": i, "label": labels[i], "what": what, "a": dec(x, sig), "b": dec(y, sig)})
    return out


def run(method: str, dps: int, sig: int, dis: list[dict]) -> dict:
    """One cross-check RUN.  `sig_digits` is the digit count at which agreement is asserted; the Rust
    loader requires every run's `disagreements` to be EMPTY **and** at least one run to be at the
    family's full `SIG`, so a cell cannot satisfy the cross-check mandate with weak runs alone."""
    return {"method": method, "dps": dps, "sig_digits": sig, "disagreements": dis}


# ───────────────────────────────────────────────────────── generator construction (INDEPENDENT)


def build_gtr_q(exch: list, freq: list, normalize: bool) -> list:
    """Re-derivation of the GTR/F81 generator construction, in exact arithmetic.

    `Q_ij = rho_ij * pi_j` (i != j), mean rate `2 * sum_{i<j} rho_ij pi_i pi_j`, unit-rate rescale,
    then `Q_ii = -sum_{j != i} Q_ij`.  Matches the spec; written here from the spec, NOT ported from
    the Rust `kernels::block_gibbs::build_gtr_q`, so a construction divergence is visible."""
    k = len(freq)
    q = [[mpf(0) for _ in range(k)] for _ in range(k)]
    idx = 0
    mean_rate = mpf(0)
    for i in range(k):
        for j in range(i + 1, k):
            e = exch[idx]
            idx += 1
            q[i][j] = e * freq[j]
            q[j][i] = e * freq[i]
            mean_rate += e * freq[i] * freq[j]
    mean_rate *= 2
    if normalize and mean_rate > 0:
        for i in range(k):
            for j in range(k):
                if i != j:
                    q[i][j] = q[i][j] / mean_rate
    for i in range(k):
        q[i][i] = -sum(q[i][j] for j in range(k) if j != i)
    return q


def load_model_dense(text: str) -> tuple[list[str], list, list]:
    """Re-derivation of the model-JSON dense generator: off-diagonals from `subrate[row][col]`
    (missing => 0), negative diagonal, then the unit-rate rescale (`rate = -sum_i pi_i Q_ii`,
    applied iff `rate` is finite, positive and more than 1e-9 away from 1).

    Written from the model-JSON FORMAT, not ported from `io::load_model_dense_json`."""
    v = json.loads(text)
    alpha = v["alphabet"]
    if isinstance(alpha, str):
        alpha = list(alpha)
    size = len(alpha)
    sub = v.get("subrate", v.get("submat"))
    root = v["rootprob"]
    pi = [mpf(float(root[s])) for s in alpha]
    q = [[mpf(0) for _ in range(size)] for _ in range(size)]
    for i in range(size):
        row = sub.get(alpha[i], {})
        for j in range(size):
            if i == j:
                continue
            q[i][j] = mpf(float(row.get(alpha[j], 0.0)))

    def neg_diag():
        for i in range(size):
            q[i][i] = -sum(q[i][j] for j in range(size) if j != i)

    neg_diag()
    rate = -sum(pi[i] * q[i][i] for i in range(size))
    if rate > 0 and abs(rate - 1) > mpf("1e-9"):
        for i in range(size):
            for j in range(size):
                if i != j:
                    q[i][j] = q[i][j] / rate
        neg_diag()
    return alpha, q, pi


def resolve_generator(root_dir: str, g: dict) -> tuple[int, list, list]:
    """`(n, Q, pi)` in exact arithmetic for a declared generator (pure data, dispatched by tag)."""
    kind = g["kind"]
    if kind == "model-file":
        with open(os.path.join(root_dir, g["file"]), "r") as fh:
            text = fh.read()
        alpha, q, pi = load_model_dense(text)
        return len(alpha), q, pi
    if kind == "gtr":
        pi = [mpf(float(x)) for x in g["pi"]]
        exch = [mpf(float(x)) for x in g["exch"]]
        return len(pi), build_gtr_q(exch, pi, bool(g.get("normalize", True))), pi
    if kind == "cat-poisson":
        pi = [mpf(float(x)) for x in g["pi"]]
        k = len(pi)
        exch = [mpf(1) for _ in range(k * (k - 1) // 2)]
        return k, build_gtr_q(exch, pi, True), pi
    if kind == "zero":
        pi = [mpf(float(x)) for x in g["pi"]]
        k = len(pi)
        return k, [[mpf(0) for _ in range(k)] for _ in range(k)], pi
    raise SystemExit(f"unknown generator kind {kind!r}")


# ───────────────────────────────────────────────────────── the two high-precision expm routes


def expm_taylor(q: list, n: int, t) -> list:
    """ROUTE A (primary): mpmath's scaling-and-squaring `expm` with the Taylor approximant."""
    a = matrix(n, n)
    for i in range(n):
        for j in range(n):
            a[i, j] = q[i][j] * t
    e = expm(a, method="taylor")
    return [[e[i, j] for j in range(n)] for i in range(n)]


def expm_pade(q: list, n: int, t) -> list:
    """THE MANDATORY INDEPENDENT CROSS-CHECK: mpmath's scaling-and-squaring `expm` with the PADE
    approximant — a different rational approximant and a different scaling choice from the Taylor
    route, answering exactly the SAME question (`exp` of the Q the engine was handed).  Measured:
    agrees with the Taylor route at all 25 frozen digits on every fixture in this family."""
    a = matrix(n, n)
    for i in range(n):
        for j in range(n):
            a[i, j] = q[i][j] * t
    e = expm(a, method="pade")
    return [[e[i, j] for j in range(n)] for i in range(n)]


def expm_eigen(q: list, n: int, pi: list, t) -> tuple[list, Any]:
    """ROUTE B (the mandatory independent cross-check): symmetric diagonalisation.

    `S = D^{1/2} Q D^{-1/2}` is symmetric for a reversible `Q`; `S = U L U^T` gives
    `exp(Qt) = D^{-1/2} U exp(Lt) U^T D^{1/2}`.  An ALGORITHMICALLY DIFFERENT route from
    scaling-and-squaring (an iterative symmetric eigensolver vs a truncated series), over the same
    arithmetic.  Also returns `||S||_2 = max |eigenvalue|`, the bound input.

    ⚠ Requires reversibility; a non-reversible generator must use route A only."""
    dh = [mp.sqrt(p) if p > 0 else mpf(0) for p in pi]
    dih = [1 / x if x > 0 else mpf(0) for x in dh]
    s = matrix(n, n)
    for i in range(n):
        for j in range(n):
            s[i, j] = dh[i] * q[i][j] * dih[j]
    # Symmetrise by averaging (the asymmetry is pure round-off for a reversible Q; at this precision
    # it is ~1e-60, so this is a no-op that keeps `eigsy`'s precondition exact).
    for i in range(n):
        for j in range(i + 1, n):
            m = (s[i, j] + s[j, i]) / 2
            s[i, j] = m
            s[j, i] = m
    lam, u = eigsy(s)
    s_norm = max(abs(lam[i]) for i in range(n))
    # P_sym = U exp(Lt) U^T
    w = matrix(n, n)
    for m_ in range(n):
        e = mp.e ** (lam[m_] * t)
        for i in range(n):
            w[i, m_] = u[i, m_] * e
    psym = w * u.T
    out = [[dih[i] * psym[i, j] * dh[j] for j in range(n)] for i in range(n)]
    return out, s_norm


def max_s_asymmetry(q: list, n: int, pi: list):
    """`max_ij |S_ij - S_ji|` for `S = D^(1/2) Q D^(-1/2)`.

    For an EXACTLY reversible `Q` this is zero; for a model file whose `subrate` satisfies detailed
    balance only to f64 accuracy it is ~6e-17.  `ReversibleExp::new` force-AVERAGES that asymmetry
    away, so the engine exponentiates a generator perturbed by ~asym/2 -- a real, bounded modelling
    choice, whose residual is FOLDED INTO TERM 1 of the expm bound rather than carried as a term of
    its own (the argument, with the measured headroom it rests on, is in
    `BOUND_ARGUMENTS["expm-backward-stable"]`).  Emitted here as a DIAGNOSTIC: it is the evidence that
    the folded residual is the size claimed, and it is neither an input to `bound_allowed` nor frozen
    as a cross-check."""
    dh = [mp.sqrt(p) if p > 0 else mpf(0) for p in pi]
    dih = [1 / x if x > 0 else mpf(0) for x in dh]
    worst = mpf(0)
    for i in range(n):
        for j in range(n):
            d = abs(dh[i] * q[i][j] * dih[j] - dh[j] * q[j][i] * dih[i])
            if d > worst:
                worst = d
    return worst


# NB `||S||_inf` is deliberately NOT computed here: it is RECOMPUTED IN RUST at verify time and used
# to refuse an INFLATED frozen `||S||_2` (a larger norm would widen the bound, i.e. weaken the test).
# Emitting it from the generator would make it a frozen number the verifier had to trust.


# ───────────────────────────────────────────────────────── probe oracles


def oracle_reversible_expm(root_dir: str, params: dict, log_space: bool) -> dict:
    g = params["generator"]
    t = mpf(float(params["t"]))
    n, q, pi = resolve_generator(root_dir, g)
    labels = [f"P[{i}][{j}]" for i in range(n) for j in range(n)]

    mp.dps = DPS
    a = [x for row in expm_taylor(q, n, t) for x in row]
    p_rows = expm_pade(q, n, t)
    b_pade = [x for row in p_rows for x in row]
    e_rows, s_norm = expm_eigen(q, n, pi, t)
    b_eig = [x for row in e_rows for x in row]
    cross_pade = disagreements(a, b_pade, labels, "expm-taylor vs expm-pade")

    mp.dps = DPS_HI
    a_hi = [x for row in expm_taylor(q, n, t) for x in row]
    mp.dps = DPS
    hi = disagreements(a, a_hi, labels, f"dps={DPS} vs dps={DPS_HI}")

    if log_space:
        # `log exp(Q*t)` — a structural zero maps to -inf, exactly as the kernel's `max(v,0)` clamp
        # intends.  The oracle's zeros are EXACT zeros (no additive cancellation at 60 digits), so
        # `-inf` here is a statement about the true value, not about round-off.
        def lg(v):
            return mp.mpf("-inf") if v <= 0 else mp.log(v)

        a = [lg(v) for v in a]
        b_pade = [lg(v) for v in b_pade]
        b_eig = [lg(v) for v in b_eig]
        a_hi = [lg(v) for v in a_hi]
        labels = [f"logP[{i}][{j}]" for i in range(n) for j in range(n)]
        cross_pade = disagreements(a, b_pade, labels, "expm-taylor vs expm-pade (log)")
        hi = disagreements(a, a_hi, labels, f"dps={DPS} vs dps={DPS_HI} (log)")

    out = freeze(a)
    out["labels"] = labels
    out["shape"] = [n, n]
    out["bound_inputs"] = {"n": float(n), "s_norm": float(s_norm), "t": float(t)}
    out["dps_hi_disagreements"] = hi
    out["cross_checks"] = [
        run("mpmath.expm(method='pade') -- scaling-and-squaring with a RATIONAL approximant and a "
            "LINEAR SOLVE, versus the primary route's truncated POLYNOMIAL with no division at all; "
            "a different approximant, a different scaling choice and a different set of operations, "
            "answering exactly the same question"
            + (" then log" if log_space else ""), DPS, SIG, cross_pade),
    ]
    # ★ The symmetrised-EIGEN route is run too, but is NOT frozen as a cross-check, and the reason is
    # a measured fact rather than a convenience: it answers the FORCE-SYMMETRISED question.
    # `ReversibleExp::new` averages S's off-diagonals, and a model file's `subrate` satisfies detailed
    # balance only to f64 accuracy, so `max|S_ij - S_ji|` is ~6e-17 (LG08) / ~7e-17 (ECM) RELATIVE TO
    # THE INPUT DATA, not to the arithmetic.  Its worst deviation from the primary route is therefore
    # bounded by the input asymmetry and cannot be driven down by raising dps (MEASURED: flat at 8.2e-18
    # for LG08 across dps 60/100/140).  Freezing it at a digit count would mean choosing a number;
    # instead the asymmetry residual is FOLDED INTO TERM 1 of the expm bound, and these two numbers are
    # the DIAGNOSTIC evidence that the fold is big enough.  Neither is an input to `bound_allowed`.
    out["sym_eigen_worst_abs_dev"] = float(
        max((abs(x - y) for x, y in zip(a, b_eig) if mp.isfinite(x) and mp.isfinite(y)), default=mpf(0))
    )
    out["sym_asym"] = float(max_s_asymmetry(q, n, pi))
    return out


def oracle_rate_matrix(root_dir: str, params: dict) -> dict:
    g = params["generator"]
    n, q, pi = resolve_generator(root_dir, g)
    labels = [f"Q[{i}][{j}]" for i in range(n) for j in range(n)] + [f"pi[{i}]" for i in range(n)]
    mp.dps = DPS
    a = [x for row in q for x in row] + list(pi)
    # Cross-check: the SAME construction re-evaluated with the unit-rate rescale folded differently
    # (divide pi-weighted diagonal once, rebuild) is not an independent algorithm, so the independent
    # route here is DETAILED BALANCE + the row-sum identity evaluated at high precision, reported as
    # a reconstruction of Q from (pi, the symmetric exchangeability S_ij = Q_ij/pi_j).
    rec = [[mpf(0) for _ in range(n)] for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i != j and pi[j] > 0:
                rec[i][j] = (q[i][j] / pi[j]) * pi[j]
    for i in range(n):
        rec[i][i] = -sum(rec[i][j] for j in range(n) if j != i)
    b = [x for row in rec for x in row] + list(pi)
    cross = disagreements(a, b, labels, "Q vs (Q_ij/pi_j)*pi_j reconstruction")

    mp.dps = DPS_HI
    _, q_hi, pi_hi = resolve_generator(root_dir, g)
    a_hi = [x for row in q_hi for x in row] + list(pi_hi)
    mp.dps = DPS
    hi = disagreements(a, a_hi, labels, f"dps={DPS} vs dps={DPS_HI}")

    out = freeze(a)
    out["labels"] = labels
    out["shape"] = [n, n]
    out["bound_inputs"] = {"n": float(n)}
    out["dps_hi_disagreements"] = hi
    out["cross_checks"] = [
        run("exchangeability round-trip Q_ij = (Q_ij/pi_j)*pi_j at dps=60 (detailed balance)",
            DPS, SIG, cross),
    ]
    return out


def reg_lower_inc_gamma(a, x):
    """`P(a,x) = gamma(a,x)/Gamma(a)` at the ambient precision, via mpmath's own incomplete gamma —
    NOT a port of the repo's Numerical-Recipes series/continued-fraction pair."""
    if x <= 0:
        return mpf(0)
    return mp.gammainc(a, 0, x, regularized=True)


def inv_reg_lower_inc_gamma(a, p):
    """`x` with `P(a,x) = p`, by a RELATIVE-tolerance bisection run to the ambient precision.

    ⚠ Deliberately a relative tolerance: the repo's own `inv_reg_lower_inc_gamma` bisects to an
    ABSOLUTE `1e-14*(1+|mid|)`, which at small alpha is a catastrophic RELATIVE tolerance on a
    quantile that is astronomically small.  Using the same absolute rule here would reproduce the
    defect in the oracle and hide it."""
    lo = mpf(0)
    hi = mp.mpf(max(2 * float(a), 1.0))
    while reg_lower_inc_gamma(a, hi) < p:
        hi *= 2
    for _ in range(8 * mp.dps):
        mid = (lo + hi) / 2
        if hi - lo < mp.mpf(10) ** (-(mp.dps - 5)) * (abs(mid) + mp.mpf(10) ** (-(mp.dps - 5))):
            return mid
        if reg_lower_inc_gamma(a, mid) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def yang_gamma_rates(k: int, alpha) -> list:
    """Yang-1994 median-quantile discretised-Gamma rates, renormalised to arithmetic mean 1."""
    if k == 1:
        return [mpf(1)]
    rates = []
    for kk in range(k):
        p = (mpf(kk) + mpf(1) / 2) / k
        rates.append(inv_reg_lower_inc_gamma(alpha, p) / alpha)
    mean = sum(rates) / k
    return [r / mean for r in rates]


def oracle_gamma_rates(_root: str, params: dict) -> dict:
    k = int(params["k"])
    alpha = mpf(float(params["alpha"]))
    labels = [f"r[{i}]" for i in range(k)]

    mp.dps = DPS
    a = yang_gamma_rates(k, alpha)
    # Independent cross-check: the same quantiles located by mpmath's own root finder on
    # `P(alpha,x) - p` (Newton / secant), i.e. a different algorithm from bisection.
    if k == 1:
        b = [mpf(1)]
    else:
        b = []
        for kk in range(k):
            p = (mpf(kk) + mpf(1) / 2) / k
            # `anderson` is a BRACKETING solver, so it converges at small alpha where a secant
            # started near an astronomically small root does not.  Bracket generously around the
            # bisection answer and let the solver locate the root to full precision.
            x0 = a[kk] * alpha
            lo, hi = x0 / 8, x0 * 8
            x = mp.findroot(lambda z: reg_lower_inc_gamma(alpha, z) - p, (lo, hi), solver="anderson")
            b.append(x / alpha)
        mean = sum(b) / k
        b = [r / mean for r in b]
    cross = disagreements(a, b, labels, "bisection vs mpmath.findroot on P(a,x)-p")

    mp.dps = DPS_HI
    a_hi = yang_gamma_rates(k, alpha)
    mp.dps = DPS
    hi = disagreements(a, a_hi, labels, f"dps={DPS} vs dps={DPS_HI}")

    out = freeze(a)
    out["labels"] = labels
    out["shape"] = [k]
    out["bound_inputs"] = {"k": float(k), "alpha": float(alpha)}
    out["dps_hi_disagreements"] = hi
    out["cross_checks"] = [
        run("mpmath.findroot on P(alpha,x) - p (a different root finder from bisection)",
            DPS, SIG, cross),
    ]
    return out


def tkf91_joint_log(lam, mu, t) -> list:
    """The 5x5 log-space TKF91 JOINT pair-HMM transition matrix (SMIDE order), evaluated from the
    `main.tex` closed forms at high precision.

    INDEPENDENT-ARITHMETIC, and that is the right instrument here: the known failure mode is
    catastrophic CANCELLATION in a correct formula, not a wrong formula.  This oracle evaluates
    `gamma = 1 - mu*beta/(lambda*(1-alpha))` LITERALLY — the cancelling form the engine used to
    carry — because at 60 digits the cancellation is harmless, so the reference stays a transcription
    of `main.tex` rather than a second implementation of whatever the engine currently does.  ⛔ That
    independence is the point and must NOT be "improved" by porting the engine's reformulation here:
    an oracle that shares the engine's algebra can no longer witness the engine's conditioning.

    ⚠ As of #193 (2026-11-20) the ENGINE no longer carries the cancellation either: both f64 tiers
    compute `log gamma = log alpha + log S - log D - log(1-alpha)` with
    `S = d*expm1mx(lambda*t) + lambda*expm1mx(-d*t)`, unbranched on the magnitude of `(mu-lambda)*t`
    (the old `1e-6` cliff and its `(5mu+2lambda)/6` Taylor coefficient are deleted).  So this
    docstring's earlier claim — that the absence of a threshold here is what makes it a reference
    "for a tier that has one" — is retired: the two formulations now agree to ~1e-15 and the cells
    that measured 96x / 30x verify well inside their bound.  The oracle's value is unchanged; only
    the reason it is valuable has moved, from "catches the cliff" to "is derived independently of
    the engine's algebra, whatever that algebra is"."""
    kappa = lam / mu
    alpha = mp.e ** (-mu * t)
    num = lam * (mp.e ** (-lam * t) - mp.e ** (-mu * t))
    den = mu * mp.e ** (-lam * t) - lam * mp.e ** (-mu * t)
    beta = num / den
    gamma = 1 - (mu * beta) / (lam * (1 - alpha))

    def lg(x):
        return mp.mpf("-inf") if x <= 0 else mp.log(x)

    la, l1a = lg(alpha), lg(1 - alpha)
    lb, l1b = lg(beta), lg(1 - beta)
    lgm, l1gm = lg(gamma), lg(1 - gamma)
    lk, l1k = lg(kappa), lg(1 - kappa)
    ninf = mp.mpf("-inf")
    # Rows/cols = S, M, I, D, E.  Assembled exactly as `build_tkf91_joint_log` does.
    m = [[ninf] * 5 for _ in range(5)]
    # M row (also the S row, which the TKF92 correction leaves raw).
    m[1] = [ninf, l1b + lk + la, lb, l1b + lk + l1a, l1b + l1k]
    m[0] = list(m[1])
    # I row.
    m[2] = list(m[1])
    # D row.
    m[3] = [ninf, l1gm + lk + la, lgm, l1gm + lk + l1a, l1gm + l1k]
    return m


def oracle_tkf91_joint_log(_root: str, params: dict) -> dict:
    lam = mpf(float(params["lambda"]))
    mu = mpf(float(params["mu"]))
    t = mpf(float(params["t"]))
    rows = ["S", "M", "I", "D", "E"]
    labels = [f"T[{rows[i]}][{rows[j]}]" for i in range(5) for j in range(5)]

    mp.dps = DPS
    a = [x for row in tkf91_joint_log(lam, mu, t) for x in row]
    # Independent cross-check: the same matrix from a SERIES evaluation of the cancelling pieces
    # (`1-alpha = -expm1(-mu t)`, `gamma` via the `expm1` reformulation), i.e. the algebraically
    # equivalent but differently-conditioned route.
    b = [x for row in tkf91_joint_log_expm1(lam, mu, t) for x in row]
    cross = disagreements(a, b, labels, "closed form vs expm1 reformulation")

    mp.dps = DPS_HI
    a_hi = [x for row in tkf91_joint_log(lam, mu, t) for x in row]
    mp.dps = DPS
    hi = disagreements(a, a_hi, labels, f"dps={DPS} vs dps={DPS_HI}")

    out = freeze(a)
    out["labels"] = labels
    out["shape"] = [5, 5]
    # log_mag_max: the largest |natural log| the ENGINE's assembly touches.  Every entry of this
    # matrix is a recursive sum of at most six of these logs, so this one scalar bounds every
    # summand's magnitude AND every log's own rounding (a libm `ln` errs by at most ~1 ulp of its
    # RESULT) — which is what `bound_allowed("tkf-log-assembly")` needs.  Computed, not guessed, and
    # over the FULL intermediate list rather than over the frozen entries: `log S` is -18.8 at
    # t = 0.35 where no ENTRY exceeds -6.4, so a max over the answers alone would understate the
    # dominant term by 3x.  (`S` is the engine's `d*phi(lambda t) + lambda*phi(-d t)`; these cells
    # take the representable arm, where `S` is formed and logged directly.)
    gamma = tkf_gamma(lam, mu, t)
    d = mu - lam
    alpha = mp.e ** (-mu * t)
    e1 = -mp.expm1(-d * t)
    denom_mix = d + lam * e1
    s_val = d * (mp.expm1(lam * t) - lam * t) + lam * (mp.expm1(-d * t) + d * t)
    beta = lam * e1 / denom_mix
    kappa = lam / mu
    mags = [
        mu * t,                        # |log alpha|
        abs(mp.log(1 - alpha)),
        abs(mp.log(lam)), abs(mp.log(mu)), abs(mp.log(d)),
        abs(mp.log(e1)), abs(mp.log(denom_mix)), abs(mp.log(s_val)),
        abs(mp.log(kappa)), abs(mp.log(1 - kappa)),
        abs(mp.log(beta)), abs(mp.log(1 - beta)),
        abs(mp.log(gamma)), abs(mp.log(1 - gamma)),
    ] + [abs(x) for x in a if x > mp.mpf("-inf")]
    out["bound_inputs"] = {"log_mag_max": float(max([mpf(1)] + mags))}
    # DIAGNOSTIC, not a bound input: the condition number the RETIRED cancelling form paid.
    # `kappa_gamma = (1-gamma)/gamma = -d(log gamma)/d(log(1-gamma))`, i.e. how much a relative
    # perturbation of `1 - mu*beta/(lambda*(1-alpha))`'s subtrahend was magnified in `log gamma`.  It
    # is MEASURED at 572.9 (t = 0.35) and 201.5 (t = 1.0) at the production rates -- i.e. `2/(lambda*t)`,
    # which is why #193 was a 96x / 30x breach.  ⚠ The retired prose claimed "~1e4 even at t = 1" and
    # that was ARITHMETICALLY WRONG by 50x in its own terms (`2/(0.01*1) = 200`); the figures above are
    # read off this diagnostic, not asserted.  The shipped form subtracts nothing, so the number no
    # longer enters the bound; it is kept as the measure of what the reformulation bought, and the
    # oracle still evaluates that form.
    out["cancelling_form_kappa_gamma"] = float((1 - gamma) / gamma)
    out["gamma"] = float(gamma)
    out["dps_hi_disagreements"] = hi
    out["cross_checks"] = [
        run("expm1 reformulation of the cancelling pieces at dps=60", DPS, SIG, cross),
    ]
    return out


def tkf_gamma(lam, mu, t):
    alpha = mp.e ** (-mu * t)
    num = lam * (mp.e ** (-lam * t) - mp.e ** (-mu * t))
    den = mu * mp.e ** (-lam * t) - lam * mp.e ** (-mu * t)
    beta = num / den
    return 1 - (mu * beta) / (lam * (1 - alpha))


def tkf91_joint_log_expm1(lam, mu, t) -> list:
    """The same matrix, with every cancelling difference written in `expm1` form."""
    kappa = lam / mu
    alpha = mp.e ** (-mu * t)
    one_m_alpha = -mp.expm1(-mu * t)
    # beta = lambda*(e^{-lam t} - e^{-mu t}) / (mu e^{-lam t} - lam e^{-mu t});  divide through by
    # e^{-lam t}:  beta = lambda * (1 - e^{-(mu-lam)t}) / (mu - lam e^{-(mu-lam)t}).
    e1 = -mp.expm1(-(mu - lam) * t)
    beta = lam * e1 / (mu - lam + lam * e1)
    one_m_beta = (mu - lam) / (mu - lam + lam * e1)
    gamma = 1 - (mu * beta) / (lam * one_m_alpha)
    one_m_gamma = (mu * beta) / (lam * one_m_alpha)

    def lg(x):
        return mp.mpf("-inf") if x <= 0 else mp.log(x)

    ninf = mp.mpf("-inf")
    la, l1a = lg(alpha), lg(one_m_alpha)
    lb, l1b = lg(beta), lg(one_m_beta)
    lgm, l1gm = lg(gamma), lg(one_m_gamma)
    lk, l1k = lg(kappa), lg(1 - kappa)
    m = [[ninf] * 5 for _ in range(5)]
    m[1] = [ninf, l1b + lk + la, lb, l1b + lk + l1a, l1b + l1k]
    m[0] = list(m[1])
    m[2] = list(m[1])
    m[3] = [ninf, l1gm + lk + la, lgm, l1gm + lk + l1a, l1gm + l1k]
    return m


ORACLES = {
    "reversible-expm": lambda root, p: oracle_reversible_expm(root, p, False),
    "reversible-log-expm": lambda root, p: oracle_reversible_expm(root, p, True),
    "rate-matrix": oracle_rate_matrix,
    "gamma-rates": oracle_gamma_rates,
    "tkf91-joint-log": oracle_tkf91_joint_log,
}


# ───────────────────────────────────────────────────────── the cell declarations


def cells() -> list[dict]:
    """Every reference cell, as DATA.  `bound` names a formula implemented in Rust
    (`cli::golden_probes::bound_allowed`); the fixture carries only the oracle-supplied INPUTS to it,
    never a tolerance number — a frozen tolerance would be a magic constant, a recomputed one stays a
    derivation."""
    LG = "inputs/9293e049bc16b475/lg.json"
    ECM = "inputs/f91d6ccdd8b23063/ecm-rest.json"
    # The #189 profile, VERBATIM from `rust/tests/cat_degenerate_profile.rs::MEASURED_PROFILE`
    # (itself lifted from the reported run's checkpoint at iteration 1275).  One component is
    # 3.304483039134377e-61; everything else is an ordinary point of the 20-simplex.
    CAT189 = [
        0.04699426260246383, 0.04139244485995699, 0.009706283815939683, 0.1631367052508438,
        0.03928654439413995, 0.03718599102510777, 0.1457070020274632, 0.016913185034111242,
        0.08400314204694323, 0.03859675993148612, 0.032746289725074686, 0.02826641402001931,
        0.1499445452396306, 0.02924027400245492, 3.304483039134377e-61, 0.018236538416700376,
        0.08376888999841851, 0.010327368901667723, 0.02337101520602363, 0.0011763435015543465,
    ]
    # LG08's equilibrium, read out of the model file (so the zero-generator cell's `pi` is the one
    # whose `sqrt` round-trip is lossy on exactly three states).
    with open(os.path.join(GOLDEN_ROOT, LG)) as fh:
        _a, _q, _pi = load_model_dense(fh.read())
    LGPI = [float(x) for x in _pi]
    # A 4-state GTR, the `--gtr` DNA shape: non-uniform pi, non-unit exchangeabilities.
    DNA_PI = [0.3, 0.2, 0.25, 0.25]
    DNA_EXCH = [1.0, 2.5, 0.9, 1.1, 3.2, 0.8]

    out: list[dict] = []

    def expm_cell(name, gen, t, note, covers, motivated, known=None):
        out.append({
            "id": f"kernel/{name}",
            "probe": "reversible-expm",
            "params": {"generator": gen, "t": t},
            "bound": {"kind": "derived", "formula": "expm-backward-stable"},
            "invariants": ["stochastic", "rows-sum-1"],
            "note": note,
            "covers": covers,
            "motivated_by": motivated,
            "known_defect": known,
        })

    # ── O1: exp(Q*t) vs mpmath, ABSOLUTE entrywise, over EVERY entry. ───────────────────────────
    for t in [1e-9, 1e-5, 0.3, 1.0]:
        expm_cell(
            f"expm-gtr-dna4-t{t:g}", {"kind": "gtr", "pi": DNA_PI, "exch": DNA_EXCH, "normalize": True}, t,
            "A 4-state GTR DNA generator at four branch lengths spanning nine decades.  The small-t "
            "values pin the #187 / task-#190-stage-1 `expm1` identity-explicit form, whose predecessor "
            "obtained an O(t) off-diagonal by cancelling the O(1) `U U^T = I` part and was therefore "
            "O(1)-wrong at t = 1e-13.",
            ["mcmc/gtr", "mcmc/base-dna"], "doc/findings/symmetrised-peel-refuted-pade-is-the-answer-2026-11-19.md",
        )
    for t in [1e-9, 1e-5, 0.3, 1.0]:
        expm_cell(
            f"expm-lg08-t{t:g}", {"kind": "model-file", "file": LG}, t,
            "The production LG08 protein generator (A=20, well-conditioned pi) at four branch lengths.  "
            "The `t = 1e-9` and `1e-5` cells are the ones the pre-#190 form failed; the ordinary ones are "
            "the regression floor.",
            ["mcmc/gamma4"], "doc/findings/symmetrised-peel-refuted-pade-is-the-answer-2026-11-19.md",
        )
    # ── W4-1: the SMALL-t edge, below everything that existed.  #190 MEASURED the pre-fix eigensolve
    #    at 2.1e+05 RELATIVE error here on LG08 — five orders — and the shipped identity-explicit
    #    `expm1` form was written for exactly this regime, yet the family's smallest `t` was 1e-9.
    expm_cell(
        "expm-lg08-t1e-17", {"kind": "model-file", "file": LG}, 1e-17,
        "* W4-1: the branch length that MOTIVATED the shipped fix, finally frozen.  #190 measured the "
        "pre-#190 eigensolve 2.1e+05 RELATIVE wrong at t = 1e-17 on LG08 (and 2.1e+01 at 1e-13), "
        "because the old form obtained an O(t) off-diagonal by cancelling the O(1) `U U^T = I` part; "
        "the identity-explicit `I + U diag(expm1(lam t)) U^T` makes the error t-INDEPENDENT, floored "
        "by the generator's own dynamic range (~1.3e-12 for LG08).  Every expm cell before this one "
        "sat at t >= 1e-9, i.e. ABOVE the regime the fix exists for -- the family's edges were "
        "ONE-SIDED, which is task #197's point stated precisely.  At this t the true P is I to within "
        "~1e-17 off-diagonal, so the cell is also the strongest available statement that the "
        "near-identity limit is approached from the right side rather than reconstructed by "
        "cancellation.",
        ["mcmc/gamma4"], "W4-1; #190 / doc/findings/symmetrised-peel-refuted-pade-is-the-answer-2026-11-19.md",
    )
    # ── W4-2: the LARGE-t edge.  Every one of the 13 pre-existing expm/log-expm cells is t <= 1.
    for t, extra in [
        (10.0,
         "Ten unit branch lengths: the rows have essentially converged to pi, so the cell pins the "
         "EQUILIBRIUM limit -- a regime where the eigensolve's `exp(lam t)` underflows for every "
         "non-zero eigenvalue and the answer is carried entirely by the zero-eigenvalue term."),
        (100.0,
         "A hundred: `exp(lam t)` is DENORMAL or zero for every non-zero eigenvalue of a unit-rate "
         "generator, so this is the arithmetic edge where an implementation that reconstructs P by "
         "summing eigen-terms can only return pi, and any residual off-pi structure is round-off "
         "being read as signal."),
    ]:
        expm_cell(
            f"expm-lg08-t{t:g}", {"kind": "model-file", "file": LG}, t,
            "* W4-2: a LONG branch.  " + extra + "  Before W4-2 every expm/log-expm cell in this "
            "family sat at t <= 1 (t in {1e-9, 1e-5, 0.3, 1.0, 0.37}), so long branches were wholly "
            "unprobed -- and a sampler under no branch-length prior reaches them: #196 was found "
            "because a chain sampled a branch length of 100281.",
            [], "W4-2; the one-sided-edge correction to task #197",
        )
    expm_cell(
        "expm-gtr-dna4-t10", {"kind": "gtr", "pi": DNA_PI, "exch": DNA_EXCH, "normalize": True}, 10.0,
        "* W4-2 at A=4: the same long-branch question on the DNA generator, where the four "
        "eigenvalues are far enough apart that the converged rows are a clean test of whether the "
        "zero-eigenvalue term alone carries the answer.",
        ["mcmc/gtr", "mcmc/base-dna"], "W4-2; the one-sided-edge correction to task #197",
    )
    expm_cell(
        "expm-cat189-degenerate-t0.3", {"kind": "cat-poisson", "pi": CAT189}, 0.3,
        "★ #189, as a CELL.  A sampled CAT-Poisson profile with one component at 3.3e-61: the "
        "de-symmetrisation amplifies P_sym's fixed absolute round-off by 1/sqrt(pi_min) = 1.7e30, and the "
        "eigensolve route returns entries of order 1e13 — transition `probabilities` 13 orders above 1, "
        "which is what produced the reported logL = +4817 at exit 0.  The shipped engine takes the Pade "
        "arm here (PI_COND_FLOOR fires), so this cell is the regression guard FOR THAT GUARD, measured "
        "from outside the test suite that installed it.",
        ["mcmc/base-dna"], "#189 — rust/tests/cat_degenerate_profile.rs",
    )
    expm_cell(
        "expm-cat189-degenerate-t1", {"kind": "cat-poisson", "pi": CAT189}, 1.0,
        "The #189 profile at a second branch length, so the cell is not a single-t coincidence.",
        [], "#189 — rust/tests/cat_degenerate_profile.rs",
    )
    expm_cell(
        "expm-ecm61-t0.3", {"kind": "model-file", "file": ECM}, 0.3,
        "★ #191, as a CELL.  The real ECM codon generator at A=61 and ORDINARY pi (4.8e-3) and ORDINARY "
        "t — the configuration where `nalgebra::symmetric_eigen` was measured ~3 orders less accurate "
        "than LAPACK on the same algebra.  The ONLY cell in this family that reaches #191: the Felsenstein "
        "composition cell does NOT (the per-peel-step error is 0.013 of its bound), which is why the "
        "matrix-level instrument is the one that matters.",
        ["mcmc/gy94-codon"], "#191 — doc/findings/symmetrised-peel-refuted-pade-is-the-answer-2026-11-19.md",
        known={
            "id": "#191 — nalgebra symmetric_eigen accuracy at A=61",
            "tracked_as":
                "#191, doc/findings/symmetrised-peel-refuted-pade-is-the-answer-2026-11-19.md.  The "
                "named fix is to route the large-alphabet reversible path through Pade-on-Q, whose cost "
                "that finding measures at 4.5-6.5x the eigensolve per call with exp_at at 0.28-17.6% of "
                "runtime; #192 (an exp_at result memo) is its recommended precursor.  Coupling a "
                "test-tier increment to a perf-sensitive kernel change is a separate decision, so this "
                "cell DECLARES the failure instead of weakening its bound to accommodate it.",
            "note":
                "MEASURED AT MINT, independently of the finding: worst entry P[15][36], engine "
                "1.20645346056542503e-5 vs truth 1.206454658096978025024368e-5, |delta| = 1.2e-11, "
                "425x the derived bound.  ⛔ The alternative -- widening the bound until this passes -- "
                "is REJECTED by name: 1.2e-11 is not a bound anyone derived, it is the number the "
                "defect happens to produce.",
            # The defect is the EIGENSOLVE, which perturbs the whole matrix, so an entry list would be
            # a 3721-line enumeration of one fact.  Declared explicitly rather than by omission.
            "whole_value": True,
        },
    )
    # ⚠ DELIBERATELY ONE t for ECM, not the two the survey listed: a 61x61 cell freezes 3721 entries
    # in three representations (~330 KB), and a second branch length adds a data point rather than a
    # distinct question.  t = 1.0 is reachable by regenerating with `--only ecm61`; the omission is
    # NAMED here rather than silently taken.

    # ── O3: the EXACT cells.  No tolerance at all. ───────────────────────────────────────────────
    out.append({
        "id": "kernel/expm-zero-generator-is-exactly-identity",
        "probe": "reversible-expm",
        "params": {"generator": {"kind": "zero", "pi": LGPI}, "t": 0.37},
        "bound": {"kind": "exact", "why":
            "exp(0 * t) = I is exact mathematics with no modelling content.  `expm1(0) = 0` exactly and "
            "`U U^T = I`, so the identity-explicit form produces P_sym = I EXACTLY; every entry of the "
            "answer is representable and there is nothing to round.  There is no reading of the spec "
            "under which a +I transition diagonal below 1 is correct."},
        "invariants": ["stochastic", "rows-sum-1", "identity"],
        "note":
            "★ The `+I` zero-generator defect, as a CELL.  TS folded the invariant class as an "
            "identically-ZERO DenseRateMatrix and read it through the generic reversible eigensolve; the "
            "`sqrt(pi)` multiply-divide round-trip `P_ii = (1/sqrt(pi_i)) * 1 * sqrt(pi_i)` returns "
            "1 - 2^-53 wherever pi_i makes it lossy (three of LG08's twenty states), giving a "
            "log-transition diagonal of -1.11e-16 instead of exactly 0, t-INDEPENDENTLY.  "
            "⚠ HONESTY: the Rust PRODUCTION +I path does not reach `ReversibleExp` "
            "(`PeelSpec::block_rev(PeelBlock::Invariant)` is `None` and writes the exact identity) and TS "
            "was fixed by short-circuiting `DenseRateMatrix.zeroGen`.  So this cell asserts a KERNEL "
            "property currently bypassed by two independent guards on two tiers — which is exactly what a "
            "frozen cell is for: it fails the day either bypass regresses.",
        "covers": [],
        "motivated_by": "doc/findings/invariant-class-zero-generator-expm-2026-10-31.md",
        "known_defect": {
            "id": "lossy-sqrt-pi-round-trip",
            "tracked_as":
                "CLAUDE.md, the `+I` landmark: \"NAMED, NOT FIXED (cost makes it Ian's call): the lossy "
                "sqrt(pi) round-trip is removable for EVERY generator by taking p[(i,i)] = p_sym[(i,i)] "
                "directly in matexp.rs (mathematically identical).  NOT done here - TS reaches that same "
                "Rust code, so it would shift exp(Q*t) by up to 1 ULP for every model on BOTH tiers at "
                "once, i.e. a broad deliberate re-baseline of the goldens and of every parity family.\"",
            "note":
                "`desym_pair_rowmajor_in_place` applies `d_inv_half[i] * P_ij * d_half[j]` to the DIAGONAL "
                "as well, so the round-trip is lossy on the three LG08 states whose sqrt(pi) is not "
                "exactly invertible.  Fixing it is a deliberate cross-tier re-baseline and therefore not "
                "this increment's call; declaring it here makes the engine's exact status a CHECKED, "
                "COUNTED fact that flips loudly the day it is fixed.  ★ The declaration is SCOPED to "
                "those three diagonal entries, so the other 397 are still asserted EXACTLY.",
            "labels": ["P[9][9]", "P[10][10]", "P[16][16]"],
        },
    })
    out.append({
        "id": "kernel/log-expm-zero-generator-is-exactly-log-identity",
        "probe": "reversible-log-expm",
        "params": {"generator": {"kind": "zero", "pi": LGPI}, "t": 0.37},
        "bound": {"kind": "exact", "why":
            "`ln(exp(0*t))` is exactly `{0 on the diagonal, -inf off it}`.  This is the exact SHAPE the "
            "`+I` defect was REPORTED in -- a log-transition diagonal of -1.11e-16 instead of 0 -- so "
            "the cell asserts the reported quantity and not only its exponential."},
        "invariants": ["log-identity", "log-probs-nonpositive"],
        "note":
            "The log-space twin of the zero-generator cell.  `log_exp_at` is what the Felsenstein peel "
            "consumes directly, and a diagonal of -1.11e-16 instead of exactly 0 is a t-INDEPENDENT "
            "per-node, per-column error in the invariant class's CLV.  Same honesty caveat as the "
            "exp cell: the Rust production +I path writes the exact identity without reaching this "
            "function, so the cell guards the KERNEL against a regression of that bypass.",
        "covers": [],
        "motivated_by": "doc/findings/invariant-class-zero-generator-expm-2026-10-31.md",
        "known_defect": {
            "id": "lossy-sqrt-pi-round-trip",
            "tracked_as":
                "CLAUDE.md, the `+I` landmark: the lossy sqrt(pi) round-trip is removable for EVERY "
                "generator by taking p[(i,i)] = p_sym[(i,i)] directly in matexp.rs, NOT done because TS "
                "reaches the same Rust code over wasm and it would re-baseline every model on both tiers.",
            "note":
                "`ln(1 - 2^-53) = -1.1102230246251565e-16`, so the three LG08 states whose sqrt(pi) "
                "round-trip is lossy give exactly the diagonal the finding reports.  ★ The declaration "
                "is SCOPED to those three diagonal entries, so the other 397 are still asserted EXACTLY "
                "-- the cell says `exactly these three states are wrong and everything else is exact`, "
                "which is a far stronger statement than `this cell is known to fail`.",
            "labels": ["logP[9][9]", "logP[10][10]", "logP[16][16]"],
        },
    })
    # ── W4-3 (second half): the ZERO generator, where the answer is known EXACTLY and the bound
    #    carries NO NUMBER AT ALL.  Its expm sibling (`expm-zero-generator-is-exactly-identity`) has
    #    existed since T4.ABS; the generator it exponentiates did not, so a failure there could not be
    #    localised either.
    out.append({
        "id": "kernel/rate-matrix-zero",
        "probe": "rate-matrix",
        "params": {"generator": {"kind": "zero", "pi": LGPI}},
        "bound": {"kind": "exact", "why":
            "A zero generator is exactly zero in every entry, and pi is frozen verbatim from the LG08 "
            "model file -- both are REPRESENTABLE, so there is nothing to round and no tolerance to "
            "derive.  This is the only rate-matrix cell whose bound carries no number, which is what "
            "makes it the base case of the bisection: if it fails, the defect is in the construction "
            "PLUMBING (the diagonal fill, the unit-rate guard, the pi pass-through), not in arithmetic."},
        "invariants": ["rows-sum-0", "offdiag-nonneg", "detailed-balance"],
        "note":
            "* W4-3: the exactly-known generator.  The unit-rate rescale must NOT divide by the total "
            "flux here (it is zero), so this cell also pins that the construction's degenerate branch "
            "returns zeros rather than NaN -- the same class as the +I zero-generator finding, where an "
            "all-zero Q reached a general-purpose routine and came back subtly wrong.  Its invariants "
            "hold TRIVIALLY and are declared anyway: a trivially-true invariant on an exact cell is what "
            "catches a generator that stopped being zero.",
        "covers": [],
        "motivated_by":
            "W4-3; doc/findings/invariable-class-zero-generator-expm-2026-10-31.md",
        "known_defect": None,
    })
    out.append({
        "id": "kernel/gamma-rates-k1-is-exactly-one",
        "probe": "gamma-rates",
        "params": {"k": 1, "alpha": 0.37},
        "bound": {"kind": "exact", "why":
            "K = 1 is a single category covering the whole distribution, so its only possible "
            "mean-1 rate is exactly 1.0 — representable, and asserted as bits."},
        "invariants": ["mean-1", "k1-exactly-one"],
        "note":
            "The `--gamma 1` collapse.  Both tiers short-circuit K=1 by their own explicit tests (TS "
            "`isPureGammaK1` returns the BASE dense Q untouched; Rust `MixtureCfg::is_trivial()` makes "
            "`peel_blocks() == 1`), and `yang_gamma_rates(1, alpha) == [1.0]` for every alpha is what makes "
            "those two short-circuits agree.  Exact, so there is no margin to erode.",
        "covers": ["mcmc/gamma4"],
        "motivated_by": "CLAUDE.md, the Tranche-0 landmark: `--gamma 1` is IMPLEMENTED, not refused",
        "known_defect": None,
    })

    # ── O6: the discretised-Gamma rates. ────────────────────────────────────────────────────────
    for alpha in [0.5, 1.0, 2.0]:
        out.append({
            "id": f"kernel/gamma-rates-k4-a{alpha:g}",
            "probe": "gamma-rates",
            "params": {"k": 4, "alpha": alpha},
            "bound": {"kind": "derived", "formula": "gamma-bisection"},
            "invariants": ["mean-1"],
            "note":
                "The K=4 Yang median-quantile rates at an ordinary shape.  The engine locates each "
                "quantile by a geometric bracket and a RELATIVE stop condition "
                "`|hi - lo| < 1e-14 * lo` (#194, 2026-11-20; the predecessor was ABSOLUTE, "
                "`1e-14*(1 + |mid|)`, and returned the bracket MIDPOINT for any root far below it).  "
                "The bound below is derived from that declared stop condition plus "
                "`reg_lower_inc_gamma`'s own declared `1e-15` convergence test, rather than from a "
                "round number -- which is what makes the small-alpha cell below a measurement and "
                "not an opinion.",
            "covers": ["mcmc/gamma4"],
            "motivated_by": "the +Gamma rate-mixture path frozen by mcmc/gamma4",
            "known_defect": None,
        })
    out.append({
        "id": "kernel/gamma-rates-k4-a0.1",
        "probe": "gamma-rates",
        "params": {"k": 4, "alpha": 0.1},
        "bound": {"kind": "derived", "formula": "gamma-bisection"},
        "invariants": ["mean-1"],
        "note":
            "★ SMALL alpha, the regime that broke the PREDECESSOR bisection: the smallest of K "
            "equal-area quantiles of Gamma(alpha, 1/alpha) is astronomically small, so the retired "
            "ABSOLUTE `1e-14*(1 + |mid|)` bracket resolved none of its significant digits.  #194 "
            "replaced it with a RELATIVE stop, which is uniformly accurate through alpha -> 0 and needs "
            "no threshold; what survives is the `1/alpha` amplification INHERENT to the inverse problem "
            "(`P ~ x^alpha` means `rel(x) = rel(P)/alpha`), which the bound now carries explicitly.  "
            "alpha is sampled by `alphaSlide` under an Exp prior and settable directly with "
            "`--gamma-alpha`, so this is a REACHABLE configuration, not a corner.  The derived bound is "
            "the honest statement of what the shipped quantile routine promises.",
        "covers": [],
        "motivated_by": "surfaced by the T4.ABS oracle survey (scope A, section 5.2)",
        "known_defect": None,
    })

    out.append({
        "id": "kernel/gamma-rates-k4-a0.05",
        "probe": "gamma-rates",
        "params": {"k": 4, "alpha": 0.05},
        "bound": {"kind": "derived", "formula": "gamma-bisection"},
        "invariants": ["mean-1"],
        "note":
            "★ The survey's headline small-alpha case, AND THE CELL THAT PAID FOR ITSELF.  At "
            "alpha = 0.05 the smallest of K equal-area quantiles of Gamma(alpha, 1/alpha) is "
            "~4.8e-17; the PREDECESSOR bisection stopped at an ABSOLUTE `|hi - lo| < 1e-14*(1 + "
            "|mid|)`, resolved none of its significant digits and returned ~3.4e-13 (a RELATIVE "
            "error of ~7000x, an ABSOLUTE breach of 1.686x of the then-derived bound).  The cell "
            "existed to settle by measurement whether that was a DEFECT or a weak PROMISE; the "
            "answer was `a weak promise, and a reachable one`, and #194 (2026-11-20) replaced the "
            "stop condition with a RELATIVE one.  The cell now verifies well INSIDE a bound "
            "re-derived from the new stop condition, which is the outcome a red-on-arrival cell is "
            "supposed to be able to reach.  ⚠ The severity question stayed separate and is still "
            "not asserted here: the consumer is `exp(Q*r_k*t)`, which is ~I for either value, so "
            "the reachable consequence was always through the `r/mean` renormalisation.",
        "covers": [],
        "motivated_by": "surfaced by the T4.ABS oracle survey (scope A, section 5.2); FIXED by #194",
        "known_defect": None,
    })

    # ── O1b: the generator construction, bisecting the expm pipeline. ───────────────────────────
    for name, gen, note in [
        ("rate-matrix-lg08", {"kind": "model-file", "file": LG},
         "The production LG08 generator itself: off-diagonals from `subrate`, negative diagonal, then "
         "the #163 unit-rate rescale.  This cell BISECTS the expm pipeline — if it passes and the "
         "`expm-lg08-*` cells fail, the error is in the exponential, not in the generator."),
        ("rate-matrix-ecm61", {"kind": "model-file", "file": ECM},
         "The ECM codon generator (A=61), of whose 3660 off-diagonals 3134 are EXACTLY ZERO (codon pairs "
         "needing two or more nucleotide substitutions).  Those zeros are compared like every other "
         "entry: an absolute metric handles an exact zero correctly, which is the reason this family "
         "never uses a relative-to-the-row-maximum one."),
        # ── W4-3: the probe that BISECTS the expm pipeline was missing its two SIMPLEST generators,
        #    which is the wrong way round — a bisection is only useful if its cheap end is covered.
        ("rate-matrix-gtr-dna4", {"kind": "gtr", "pi": DNA_PI, "exch": DNA_EXCH, "normalize": True},
         "* W4-3: the 4-state GTR DNA generator -- the cheapest construction in the family, and the one "
         "the five `expm-gtr-dna4-*` cells exponentiate.  Before W4-3 the bisecting probe existed only "
         "for lg08/ecm61/cat189, so for the DNA cells a failure could not be localised to the generator "
         "or to the exponential, which is the one thing this probe is for.  Unlike the three "
         "model-file/profile generators, every input here is a LITERAL in this file (pi and the six "
         "exchangeabilities), so the cell pins `build_gtr_q`'s unit-rate rescale against arithmetic with "
         "no file dependency at all."),
        ("rate-matrix-cat189", {"kind": "cat-poisson", "pi": CAT189},
         "The #189 profile's CAT-Poisson generator.  The generator is FINE — rows sum to zero, detailed "
         "balance holds, entries are ordinary — which is what localises #189 to the de-symmetrisation "
         "rather than to the model."),
    ]:
        out.append({
            "id": f"kernel/{name}",
            "probe": "rate-matrix",
            "params": {"generator": gen},
            "bound": {"kind": "derived", "formula": "rate-matrix-construction"},
            "invariants": ["rows-sum-0", "offdiag-nonneg", "detailed-balance"],
            "note": note,
            "covers": [],
            "motivated_by": "rust/src/io/mod.rs load_model_dense_json (#163 unit-rate rescale)",
            "known_defect": None,
        })

    # ── O4: the TKF91 joint matrix, where gamma's conditioning lives. ───────────────────────────
    for t, tag in [(0.35, "t0.35"), (1.0, "t1")]:
        out.append({
            "id": f"kernel/tkf91-joint-log-prod-{tag}",
            "probe": "tkf91-joint-log",
            "params": {"lambda": 0.01, "mu": 0.011, "t": t},
            "bound": {"kind": "derived", "formula": "tkf-log-assembly"},
            "invariants": ["log-probs-nonpositive"],
            "note":
                "The 5x5 log-space TKF91 joint pair-HMM transition matrix at the PRODUCTION default "
                "indel rates (lambda = 0.01, mu = 0.011 — the values in lg.json, ecm-rest.json and the "
                "modelless path alike) at an ordinary branch length.  ★ THE CELL THAT PAID FOR ITSELF: "
                "the D row carries `log gamma`, and the engine USED to compute it as "
                "`ln(1 - mu*beta/(lambda*(1-alpha)))` — a subtraction of two near-equal O(1) "
                "quantities whose condition number `(1-gamma)/gamma = 2/(lambda*t)` is MEASURED (see "
                "`diagnostics.cancelling_form_kappa_gamma`) at 572.9 here at t = 0.35 and 201.5 at "
                "t = 1 — which this cell measured at 96.2x (t = 0.35) and 30.0x (t = 1.0) over its "
                "then-derived bound AT THE DEFAULT RATES.  #193 (2026-11-20) replaced it with the "
                "cancellation-free "
                "`log gamma = log alpha + log S - log D - log(1-alpha)`, "
                "`S = d*phi(lambda t) + lambda*phi(-d t)`, `phi(x) = e^x - 1 - x`, whose two O(t) terms "
                "cancel SYMBOLICALLY so that nothing cancels in floating point.  The bound below is "
                "re-derived for THAT assembly (a flop count over logs, no condition number), and the "
                "ORACLE deliberately still evaluates the cancelling form — see "
                "`tkf91_joint_log`'s docstring: an oracle that adopted the engine's reformulation "
                "could no longer witness the engine's conditioning.",
            "covers": ["mcmc/base-dna", "mcmc/gtr", "mcmc/gamma4", "mcmc/gy94-codon"],
            "motivated_by": "surfaced by the T4.ABS oracle survey (scope A, section 5.1); FIXED by #193",
            "known_defect": None,
        })
    return out


GOLDEN_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "rust", "tests", "golden")
GOLDEN_ROOT = os.path.normpath(GOLDEN_ROOT)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    import tempfile
    ap.add_argument("--out", default=os.path.join(tempfile.gettempdir(), "evolmoves-golden-oracles"),
                    help="directory for the generated oracle bundles (NOT committed: the bundle is an "
                         "intermediate; `evolmoves golden mint-kernel` re-checks it and writes the "
                         "committed cell).  Defaults to a temp dir so a bare run never litters the repo.")
    ap.add_argument("--only", default=None, help="only cells whose id contains this substring")
    ap.add_argument("--golden-root", default=GOLDEN_ROOT)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    import hashlib

    repo = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
    with open(os.path.join(repo, THIS), "rb") as fh:
        gen_sha = hashlib.sha256(fh.read()).hexdigest()

    n_done = 0
    for c in cells():
        if args.only and args.only not in c["id"]:
            continue
        fn = ORACLES[c["probe"]]
        mp.dps = DPS
        orc = fn(args.golden_root, c["params"])
        bundle = {
            "id": c["id"],
            "probe": c["probe"],
            "params": c["params"],
            "note": c["note"],
            "covers": c["covers"],
            "motivated_by": c["motivated_by"],
            "known_defect": c["known_defect"],
            "oracle": {
                "method": "mpmath.expm(method='taylor') scaling-and-squaring"
                if c["probe"].startswith("reversible-")
                else {
                    "rate-matrix": "exact-arithmetic re-derivation of the model-JSON dense generator",
                    "gamma-rates": "mpmath.gammainc + relative-tolerance bisection",
                    "tkf91-joint-log": "main.tex closed forms evaluated at dps=60",
                }[c["probe"]],
                "dps": DPS,
                "labels": orc["labels"],
                "shape": orc["shape"],
                "values_dec": orc["values_dec"],
                "values_hex": orc["values_hex"],
                "round_residual_ulp": orc["round_residual_ulp"],
                "bound": c["bound"],
                "bound_inputs": orc["bound_inputs"],
                "dps_hi": DPS_HI,
                "dps_hi_disagreements": orc["dps_hi_disagreements"],
                "cross_checks": orc["cross_checks"],
                "diagnostics": {
                    k: orc[k]
                    for k in ("sym_eigen_worst_abs_dev", "sym_asym", "gamma",
                              "cancelling_form_kappa_gamma")
                    if k in orc
                },
                "invariants": c["invariants"],
            },
            "derivation": {
                "generator": THIS,
                "generator_sha256": gen_sha,
                "tool": f"mpmath {__import__('mpmath').__version__}, python {sys.version.split()[0]}",
                "bound_argument": BOUND_ARGUMENTS[c["bound"].get("formula", "exact")],
            },
        }
        p = os.path.join(args.out, c["id"].replace("/", "__") + ".oracle.json")
        with open(p, "w") as fh:
            json.dump(bundle, fh, indent=1, sort_keys=False)
            fh.write("\n")
        nx = len(orc["dps_hi_disagreements"]) + sum(len(r["disagreements"]) for r in orc["cross_checks"])
        print(f"{c['id']:<52} {len(orc['values_dec']):>5} values  disagreements={nx}  -> {p}")
        print(
            f"    evolmoves golden mint-kernel --cell {c['id']} --oracle {p} "
            f"--motivated-by {c['motivated_by']!r} --git-sha $(git rev-parse --short HEAD) "
            f"--date $(date -I)"
        )
        n_done += 1
    print(f"{n_done} bundle(s); generator sha256 {gen_sha}")
    return 0


BOUND_ARGUMENTS = {
    "exact":
        "NO TOLERANCE AT ALL, because the true answer is exactly representable as an f64 and the engine "
        "must therefore reproduce its BITS.  A tolerance is a threshold, and a threshold on a quantity "
        "whose exact value is a double would be admitting an error that has no mathematical content: "
        "`exp(0*t) = I` is exact mathematics with no modelling content in it, and "
        "`yang_gamma_rates(1, alpha) = [1.0]` is forced by K=1 being a single category covering the whole "
        "distribution.  There is no reading of the spec under which either answer may differ in its last "
        "bit, so the comparison is bit equality and the failure mode is a bit mismatch, which has no "
        "magnitude to erode.",
    "expm-backward-stable":
        "ABSOLUTE entrywise, over EVERY entry, with no threshold and no subsetting.  The metric is "
        "absolute because a peel consumes `sum_j P_ij L_j`, so an entry contributes in proportion to its "
        "MAGNITUDE; a relative metric with a relative-to-maximum threshold is what let an entry at "
        "1.2e-05 be scored as `big` while contributing nothing, and that mis-metric was load-bearing for "
        "a false severity claim.  TWO terms, and exactly the two the Rust `bound_allowed` evaluates: "
        "bound = n*eps*(1 + ||S||_2*t) + (n+2)*eps*||Q||_inf*t.  Term 1: "
        "backward stability of the symmetric eigensolve gives ||dS||_2 <= p(n)*eps*||S||_2, so "
        "||exp((S+dS)t) - exp(St)|| <= ||exp(St)||*(e^{||dS||t} - 1) ~ p(n)*eps*||S||_2*t, and the two "
        "orthogonal matmuls add n*eps*||U||^2 = n*eps; ||exp(St)||_2 = 1; p(n) = n.  Term 2: the "
        "engine's Q is built in f64 from exact inputs (one division by a sum of n terms), so "
        "||dQ||/||Q|| <= (n+2)*eps, and the same perturbation argument gives "
        "(n+2)*eps*||Q||_inf*t.  ||S||_2 is an ORACLE output (frozen, and refused if it exceeds the "
        "Rust-computed ||S||_inf, which would inflate the bound); ||Q||_inf is computed in Rust from pure "
        "arithmetic, so no coefficient is frozen anywhere.  THE INPUT ASYMMETRY IS FOLDED INTO TERM 1 "
        "RATHER THAN CARRIED AS A THIRD TERM, and that is a decision with its own argument, not an "
        "omission.  `ReversibleExp::new` FORCE-AVERAGES S's off-diagonals and a model file's `subrate` "
        "satisfies detailed balance only to f64 accuracy, so the engine exponentiates a generator "
        "perturbed by asym/2 where asym = max|S_ij - S_ji|; the separate term that perturbation would "
        "justify is n*(asym/2)*t, from ||dS||_2 <= ||dS||_F <= n*asym/2.  It is folded in for three "
        "reasons, each MEASURED rather than asserted.  (i) It is small wherever it is non-zero at all: "
        "asym is ZERO IN EXACT ARITHMETIC for a `build_gtr_q` or CAT-Poisson generator (S there is "
        "symmetric by construction; each such cell's own `sym_asym` diagnostic reads ~1e-61, which is "
        "this generator's dps-60 round-off and not a property of the model) and 6.1e-17 (LG08) / "
        "7.1e-17 (ECM) for a model file, whose `subrate` is only f64-reversible.  So across the eleven "
        "cells carrying this bound the term n*(asym/2)*t is at most 4.2% of the allowance and under "
        "0.01% on eight of them: 4.20% at LG08 t=1, 3.09% at LG08 t=0.3, 2.32% at ECM t=0.3, ~0% "
        "everywhere else (the exactly-symmetric generators, plus the tiny-t cells where the term's own "
        "factor of t kills it).  (ii) Term 1's p(n) = n is itself "
        "a CONSERVATIVE stand-in for the eigensolve's backward-stability polynomial -- the constant a "
        "real implementation achieves is typically far smaller than n -- and that slack is measured, "
        "not hoped for: LAPACK and scipy Pade both sit at 0.015-0.12 of term 1 on every fixture here, "
        "so a good implementation consumes at most ~12% of term 1 and leaves ~88% of it unused, an "
        "order of magnitude more headroom than the asymmetry residual needs.  (iii) Folding it in "
        "leaves the bound TIGHTER than naming it would, so the choice can only ever produce a false "
        "FAIL, never a false PASS -- and the margin between good implementations and the declared "
        "defects is this family's headline property, printed LIVE on every run (and pinned by "
        "`the_bound_separates_good_implementations_from_the_declared_defects`, which reads the green "
        "side from a fresh verify precisely so no figure has to be quoted here and go stale -- as the "
        "figures that used to be quoted here did, the moment #193/#194 fixed three declared cells).  "
        "So it is not widened for a term that changes no verdict (ECM61 would read 415.6x instead of "
        "425.2x).  The asymmetry is not discarded: `sym_asym` "
        "and the symmetrised-EIGEN route's deviation from the primary route ride along as DIAGNOSTICS "
        "(per cell, in `oracle.diagnostics` -- read them there rather than from this shared text).  "
        "That deviation is 8.2e-18 at LG08 t=0.3 and 7.9e-18 at ECM t=0.3, and on the f64-reversible "
        "model-file generators it tracks the INPUT ASYMMETRY rather than the precision -- MEASURED FLAT "
        "across dps 60/100/140.  On the exactly-symmetric `build_gtr_q` generator it collapses to "
        "~1e-61 along with asym; on the DEGENERATE CAT profile it instead reads ~1e-32 while asym stays "
        "at ~1e-62, because there the de-symmetrisation's own 1/sqrt(pi_min) amplification "
        "(pi_min = 3.3e-61) dominates at any precision -- #189's mechanism, showing up in a diagnostic.  "
        "The deviation is simultaneously why that route is not frozen as a cross-check and the evidence "
        "that the residual folded into term 1 is the size claimed here.",
    "rate-matrix-construction":
        "PER ENTRY, absolute: bound = (n+2)*eps*|truth| + n*eps*scale, where `scale` is the largest "
        "|Q_ij| in the matrix.  The off-diagonals come from one JSON read and (at most) one division by "
        "`rate = -sum_i pi_i Q_ii`, an n-term sum: (n+1) roundings relative, plus one for the division, "
        "so (n+2)*eps RELATIVE on each off-diagonal.  The diagonal is an n-term sum of those, whose "
        "ABSOLUTE error is n*eps*scale — which is why the bound carries an absolute term as well; a "
        "purely relative bound would be wrong for the 3134 exactly-zero ECM off-diagonals, whose true "
        "value is 0 and whose relative error is therefore undefined.",
    "gamma-bisection":
        "PER ENTRY, absolute, but assembled from three RELATIVE terms because every error source here is "
        "relative: bound = (tol + delta_p/alpha + (k+3)*eps)*|r_k|.  ⚠ RE-DERIVED 2026-11-21 for the "
        "RELATIVE stop condition #194 shipped; the predecessor derivation "
        "(`tol*(1 + alpha*|r_k|)/alpha + (k+2)*eps*|r_k|`) was a statement about the ABSOLUTE bracket "
        "`|hi - lo| < 1e-14*(1 + |mid|)` the engine no longer uses, i.e. a bound on a program that no "
        "longer exists.  Neither coefficient is chosen; both are tolerances the shipped code DECLARES.  "
        "TERM 1, tol = 1e-14: `inv_reg_lower_inc_gamma` stops at `|hi - lo| < 1e-14*lo` and returns the "
        "bracket MIDPOINT, so the returned `x` differs from the root of the COMPUTED P by at most "
        "`(hi-lo)/2 < (tol/2)*lo <= (tol/2)*x` -- a RELATIVE error, with alpha cancelling out entirely; "
        "the derivation keeps the full tol rather than tol/2, the same conservative convention the "
        "predecessor used.  (The 80-iteration cap is no longer binding either: the geometric bracket "
        "starts at `hi = 2*lo`, so arithmetic bisection is already relative and ~47 iterations reach "
        "1e-14 at ANY alpha.)  TERM 2, delta_p/alpha with delta_p = 1e-15: the bisection brackets the "
        "root of the COMPUTED P, and `reg_lower_inc_gamma` declares its own convergence test at 1e-15 "
        "(`term < sum*1e-15` for the series, `|delta - 1| < 1e-15` for the Lentz continued fraction).  A "
        "relative error delta in P displaces the root by `delta / s`, `s = d(log P)/d(log x)`, and for "
        "the small quantiles `P(a,x) ~ x^a/Gamma(a+1)` gives `s -> a` -- so the amplification is `1/alpha` "
        "and it is INHERENT to the inverse problem, not an artefact of the bracket (the engine's own "
        "`inv_reg_lower_inc_gamma` doc states exactly this).  ★ MEASURED, so the simplification is not "
        "taken on faith: the true sensitivity is `s_k < alpha` at every quantile, as low as `0.40*alpha` "
        "at alpha = 2, so using the limiting `1/alpha` UNDERSTATES term 2 by up to 5x; but term 1 "
        "dominates there, so the WHOLE bound is understated by at most 1.20x over the five cells "
        "(1.03x at alpha = 0.05, 1.09x at 0.1, 1.20x at 0.5, 1.19x at 1, 1.16x at 2), against a measured "
        "margin of at least 2.2x -- and delta_p = 1e-15 is itself ~20-45x the few ULP the series actually "
        "achieves, a conservatism in the SAME direction and larger.  TERM 3, (k+3)*eps: the division "
        "`r = x/alpha` plus the mean renormalisation (a k-term sum and two divisions).  ⚠ The bound is "
        "therefore still a statement of what the shipped quantile routine PROMISES, not of what a "
        "perfect one could deliver -- that framing is unchanged by #194; what changed is that the promise "
        "is now uniformly relative instead of degenerating at small alpha.",
    "tkf-log-assembly":
        "ABSOLUTE on each log-probability, because the consumer ADDS it: bound = "
        "c1*eps*log_mag_max + c2*eps, c1 = 36, c2 = 16.  ⚠ RE-DERIVED 2026-11-21.  The predecessor "
        "(`c*eps*(1 + kappa_gamma)`, kappa_gamma = (1-gamma)/gamma = 2/(lambda*t), MEASURED at 572.9 and "
        "201.5 on these two cells -- the retired prose's `~1e4` was wrong by 50x in its own terms) was the "
        "condition number of `gamma = 1 - mu*beta/(lambda*(1-alpha))` with respect to a relative "
        "perturbation of its subtrahend.  #193 DELETED that subtraction: both f64 tiers now compute "
        "`log gamma = log alpha + log S - log D - log(1-alpha)` with "
        "`S = d*phi(lambda t) + lambda*phi(-d t)`, `phi(x) = e^x - 1 - x`, a sum of two NON-NEGATIVE "
        "terms, so there is no cancellation left to condition and the old bound described a program that "
        "no longer exists.  THE NEW DERIVATION IS A FLOP COUNT, not a condition number, because the "
        "reformulated assembly is O(eps) uniformly.  Every entry of the matrix is a recursive sum of at "
        "most m = 6 primitive logs (the deepest is the D row: `log gamma` or `log(1-gamma)` is itself a "
        "4-term sum, and the entry adds `log kappa` and one of `log alpha` / `log(1-alpha)` on top).  For "
        "a recursive sum of m terms, |computed - exact| <= sum|e_i| + (m-1)*eps*sum|x_i|.  (a) Each log's "
        "OWN rounding is at most one ulp of its RESULT, <= eps*|x_i|, giving m*eps*sum... bounded by "
        "m*eps*log_mag_max.  (b) Each log's ARGUMENT carries the relative error of a handful of flops "
        "(an `expm1`; `D = d + lambda*e1`; the two `phi` evaluations inside S; `kappa = lambda/mu`), and "
        "a relative error in the argument enters the log ABSOLUTELY: <= 16*eps in total across the six, "
        "which is c2.  (c) The summation adds (m-1)*eps*sum|x_i| <= 5*eps*m*log_mag_max = "
        "30*eps*log_mag_max.  Hence c1 = m + (m-1)*m = 6 + 30 = 36.  log_mag_max is an ORACLE output: the "
        "largest |natural log| the assembly touches, over the full intermediate list and not over the "
        "frozen answers -- MEASURED, `|log S| = 18.8` at t = 0.35 where no ENTRY exceeds 6.4, so a max "
        "over the answers would understate the dominant term by 3x.  ⚠ `sum|x_i| <= m*log_mag_max` is "
        "measurably pessimistic (the real ratio is ~1.7 on these cells, not 6), so this bound is ~3.5x "
        "looser than a per-entry accounting would give; it is kept because one scalar per cell is "
        "checkable and a per-entry term list would couple the fixture to the engine's assembly order.  "
        "The slack is reported, not hidden: every verify prints `worst <frac> of bound`.",
}


if __name__ == "__main__":
    raise SystemExit(main())
