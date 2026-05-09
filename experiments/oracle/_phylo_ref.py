"""
Exact-LSE Forward DP through a Boss-emitted phylo-composed machine,
constrained to a specific column-token alignment.

Replaces `boss --loglike` per alignment for fixture-baking purposes.
The boss-internal Forward uses an approximate lookup-table
log-sum-exp (`LOG_SUM_EXP_LOOKUP_MAX = 10`); this Python implementation
uses exact `math.log1p(math.exp(.))`, lifting the per-bucket-sum
precision floor in the constrained-DP tests from ~5e-5 to ~1e-12
(summation-order rounding only).

Adapted from `~/machineboss/t/rust/_phylo_ref.py:multidim_forward`,
which sums over all alignments.  Here we constrain to one specific
column-token sequence — a 1D Forward over alignment columns.

Used only at fixture-bake time (developer-side); tests consume the
baked log_p values without a Python dependency.
"""
import json
import math
import os


def lse(a, b):
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    hi, lo = (a, b) if a >= b else (b, a)
    return hi + math.log1p(math.exp(lo - hi))


def eval_w(w, p):
    if isinstance(w, (int, float)):
        return float(w)
    if isinstance(w, str):
        return p[w]
    if isinstance(w, list):
        out = 1.0
        for a in w:
            out *= eval_w(a, p)
        return out
    if isinstance(w, dict):
        for op, args in w.items():
            if op == '*':
                out = 1.0
                for a in args:
                    out *= eval_w(a, p)
                return out
            if op == '/':
                return eval_w(args[0], p) / eval_w(args[1], p)
            if op == '+':
                return sum(eval_w(a, p) for a in args)
            if op == '-':
                return eval_w(args[0], p) - eval_w(args[1], p)
            if op == 'log':
                return math.log(eval_w(args, p))
            if op == 'exp':
                return math.exp(eval_w(args, p))
            if op == 'not':
                return 1.0 - eval_w(args, p)
            if op == 'pow':
                return eval_w(args[0], p) ** eval_w(args[1], p)
            if op == 'geomsum':
                return 1.0 / (1.0 - eval_w(args, p))
            raise ValueError(f"unknown op: {op}")
    raise ValueError(w)


def expand_defs(defs, params):
    """Iteratively resolve all `defs` to numeric values given free `params`."""
    full = dict(params)
    for _ in range(200):
        ch = False
        for k, v in defs.items():
            try:
                vv = eval_w(v, full)
                if k not in full or full[k] != vv:
                    full[k] = vv
                    ch = True
            except (KeyError, ZeroDivisionError, TypeError):
                pass
        if not ch:
            break
    return full


def _parse_legacy_tok(tok, sep=':', odelim='{', cdelim='}'):
    """Parse a legacy Boss pair-token (sep `:`, delim `{}`).  Returns
    a nested list where leaves are strings (possibly empty) and pairs
    are 2-element lists.

    Examples (3-leaf tree ((A,B)P, C)R):
        '{0:1}:0'  -> [['0', '1'], '0']     # all three present
        '{0:}:1'   -> [['0', ''], '1']      # B missing
        ':0'       -> ['', '0']             # inner pair empty
        ':'        -> ['', '']              # everything missing
    """
    if not tok:
        return ""
    # Strip outer delimiters if they wrap the entire token.
    if tok.startswith(odelim) and tok.endswith(cdelim):
        depth = 0
        wraps_all = True
        for i, c in enumerate(tok):
            if c == odelim:
                depth += 1
            elif c == cdelim:
                depth -= 1
            if depth == 0 and i < len(tok) - 1:
                wraps_all = False
                break
        if wraps_all:
            tok = tok[1:-1]
    # Find the outermost separator (depth-0 occurrence).
    depth = 0
    for i, c in enumerate(tok):
        if c == odelim:
            depth += 1
        elif c == cdelim:
            depth -= 1
        elif c == sep and depth == 0:
            left = tok[:i]
            right = tok[i + 1:]
            return [_parse_legacy_tok(left, sep, odelim, cdelim),
                    _parse_legacy_tok(right, sep, odelim, cdelim)]
    return tok


def parse_tok(tok):
    """Parse a pair-token.  Tries JSON-array form (`[a,b],c`) first;
    falls back to legacy `:`-separated `{}`-wrapped form
    (`{a:b}:c`) — the format used by older boss fixtures and by the
    `--pair-sep ":" --pair-delim "{}"` flag combo.  Bare symbols
    (alphabet leaves at L=1) pass through unchanged."""
    if not tok:
        return ""
    c = tok[0]
    if c in '["-' or c.isdigit():
        try:
            return json.loads(tok)
        except json.JSONDecodeError:
            pass
    if c == '{' or ':' in tok:
        return _parse_legacy_tok(tok)
    return tok


def merge_shape(a, b):
    """Take the structural union of two parsed pair-tokens (used to
    discover the leaf template)."""
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            raise ValueError(f"shape mismatch: {a} vs {b}")
        return [merge_shape(x, y) for x, y in zip(a, b)]
    if isinstance(a, list):
        return a
    if isinstance(b, list):
        return b
    return a or b


def count_leaves(tmpl):
    if isinstance(tmpl, list):
        return sum(count_leaves(x) for x in tmpl)
    return 1


def decode(tok, tmpl, out):
    """Walk a pair-token in lockstep with the template, appending
    per-leaf symbols (or `None` for missing leaves) to `out`."""
    if isinstance(tmpl, list):
        if tok == "":
            for s in tmpl:
                decode("", s, out)
            return
        if not isinstance(tok, list):
            raise ValueError("non-empty leaf where array expected")
        for ti, ts in zip(tok, tmpl):
            decode(ti, ts, out)
    else:
        out.append(tok if tok != "" else None)


def _load_machine(machine_json_or_path):
    if isinstance(machine_json_or_path, dict):
        return machine_json_or_path
    if isinstance(machine_json_or_path, str):
        if os.path.exists(machine_json_or_path):
            with open(machine_json_or_path) as f:
                return json.load(f)
        return json.loads(machine_json_or_path)
    raise TypeError(machine_json_or_path)


def _classify_transitions(machine, params):
    """Bucket every transition into (silent, emitting), with emission
    profiles decoded against the leaf template and emitting
    transitions grouped by (delta, syms) for O(1) per-column lookup.

    Returns (silent_transitions, emit_by_profile, leaf_template), where
    `emit_by_profile` is a dict {(deltas, syms): [(src, dst, log_w)]}.
    """
    full = expand_defs(machine.get('defs', {}), params)
    states = machine['state']

    tmpl = None
    for s in states:
        for t in s.get('trans', []):
            out = t.get('out', '')
            if not out:
                continue
            tt = parse_tok(out)
            tmpl = tt if tmpl is None else merge_shape(tmpl, tt)
    if tmpl is None:
        raise ValueError("machine has no emitting transitions")

    silent = []
    emit_by_profile = {}
    for s_idx, s in enumerate(states):
        for t in s.get('trans', []):
            w = eval_w(t.get('weight', 1), full)
            if w <= 0:
                continue
            lw = math.log(w)
            d = t['to']
            out = t.get('out', '')
            if not out:
                silent.append((s_idx, d, lw))
            else:
                profile = []
                decode(parse_tok(out), tmpl, profile)
                deltas = tuple(0 if x is None else 1 for x in profile)
                syms = tuple(profile)
                emit_by_profile.setdefault((deltas, syms), []).append(
                    (s_idx, d, lw))
    silent.sort(key=lambda e: e[1])  # destination-order; works for the
                                      # post-null-elimination DAG of
                                      # silent transitions emitted by boss
    return silent, emit_by_profile, tmpl


def compile_machine(machine, params):
    """Pre-compile a machine for repeated `column_constrained_forward`
    calls under the same params.  Returns an opaque tuple that can be
    passed as `compiled` to `column_constrained_forward_compiled`.

    Use this when baking many alignments under the same (machine, params)
    — it amortises the weight-evaluation pass over thousands of calls."""
    machine = _load_machine(machine)
    silent, emit_by_profile, tmpl = _classify_transitions(machine, params)
    return (silent, emit_by_profile, tmpl, len(machine['state']))


def column_constrained_forward_compiled(compiled, leaves, alignment):
    """Forward DP through a pre-compiled machine, constrained to the
    column-token sequence `alignment`.  Returns log P(alignment, leaves |
    params) with exact LSE.  Use `compile_machine(machine, params)` to
    build `compiled`."""
    silent, emit_by_profile, tmpl, N = compiled
    L = count_leaves(tmpl)
    if L != len(leaves):
        raise ValueError(f"L={L} but {len(leaves)} leaves passed")

    # Decode column tokens into (delta, syms) pairs and verify that
    # the alignment fully consumes each leaf with matching symbols.
    col_emits = []
    cursors = [0] * L
    for col_idx, tok in enumerate(alignment):
        profile = []
        decode(parse_tok(tok), tmpl, profile)
        if len(profile) != L:
            raise ValueError(
                f"column {col_idx} decoded to {len(profile)} symbols, expected {L}")
        deltas = tuple(0 if x is None else 1 for x in profile)
        syms = tuple(profile)
        col_emits.append((deltas, syms))
        for k in range(L):
            if deltas[k]:
                if cursors[k] >= len(leaves[k]):
                    raise ValueError(
                        f"column {col_idx} leaf {k} overruns sequence")
                if syms[k] != leaves[k][cursors[k]]:
                    raise ValueError(
                        f"column {col_idx} leaf {k}: alignment says "
                        f"{syms[k]!r} but leaf has {leaves[k][cursors[k]]!r}")
                cursors[k] += 1
    for k in range(L):
        if cursors[k] != len(leaves[k]):
            raise ValueError(
                f"alignment consumes {cursors[k]} symbols at leaf {k}, "
                f"but leaf has length {len(leaves[k])}")

    # 1D Forward over alignment columns.
    f = [-math.inf] * N
    f[0] = 0.0
    for src, dst, lw in silent:
        if f[src] != -math.inf:
            f[dst] = lse(f[dst], f[src] + lw)

    for profile in col_emits:
        f_new = [-math.inf] * N
        for src, dst, lw in emit_by_profile.get(profile, ()):
            if f[src] != -math.inf:
                f_new[dst] = lse(f_new[dst], f[src] + lw)
        for src, dst, lw in silent:
            if f_new[src] != -math.inf:
                f_new[dst] = lse(f_new[dst], f_new[src] + lw)
        f = f_new

    return f[N - 1]


def column_constrained_forward(machine, params, leaves, alignment):
    """Convenience wrapper: compile-then-evaluate.  Use
    `compile_machine` + `column_constrained_forward_compiled` for
    repeated calls under the same (machine, params)."""
    return column_constrained_forward_compiled(
        compile_machine(machine, params), leaves, alignment)
