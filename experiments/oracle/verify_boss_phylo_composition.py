"""
Verify boss's phylo-composed machine implements:
  P_target = (∏ over edges, conditionally-normalized TKF92 6-state WFST)
            × (TKF92 singlet at root)

Strategy: project boss states onto each "component", check the projected
transitions and weights match the TKF92 cond pair HMM (per edge) and the
TKF92 singlet (at root).

We look at the 2-leaf binary boss machine — a clean, fully analyzable
case where the composition has only:
  - root singlet generator
  - cond pair HMM on edge R-A
  - cond pair HMM on edge R-B

State IDs are nested:
  ['<root_mode>', [<edgeA_state>, <edgeB_state>]]
where root_mode ∈ {start, insert, end},
edge state ∈ {begin, match, delete, insert, hold, end, wait}.
"""
import json
import math
import sys

# Load the boss machine and params used for the fixture
MACHINE = '/Users/yam/evolmoves/experiments/oracle/fixtures/raw/tree_AB_binary_jc.json'
# Params used by the bimodal 3-leaf fixture (we use the same lam/mu/r so we
# can sanity-check on a 2-leaf machine before going up to 3).
PARAMS = {
    'insRate': 0.08, 'delRate': 0.11, 'r': 0.37,
    't[A]': 0.25, 't[B]': 0.55,
}

# Boss writes most weight expressions in terms of macros (_phy0, _phy1, ...).
# Need to resolve them.
def eval_w(w, p):
    if isinstance(w, (int, float)):
        return float(w)
    if isinstance(w, str):
        if w in p:
            return p[w]
        raise KeyError(w)
    if isinstance(w, list):
        out = 1.0
        for a in w:
            out *= eval_w(a, p)
        return out
    if isinstance(w, dict):
        for op, args in w.items():
            if op == '*':
                out = 1.0
                for a in args: out *= eval_w(a, p)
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
        raise ValueError(f"unknown op in {w}")
    raise ValueError(w)


def expand_defs(defs, params):
    full = dict(params)
    for _ in range(500):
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


def main():
    with open(MACHINE) as f:
        m = json.load(f)
    full = expand_defs(m.get('defs', {}), PARAMS)
    states = m['state']

    # Build (root_mode, edgeA, edgeB) labels per state index.
    def label(x):
        if isinstance(x, list) and x:
            return x[0] if isinstance(x[0], str) else 'list'
        if isinstance(x, dict):
            return list(x.keys())[0]
        return str(type(x).__name__)

    components_of = {}
    for s in states:
        sid = s.get('id', [])
        if not (isinstance(sid, list) and len(sid) == 2):
            components_of[s.get('n', -1)] = ('?', '?', '?')
            continue
        root_mode = sid[0] if isinstance(sid[0], str) else 'other'
        inner = sid[1]
        if isinstance(inner, list) and len(inner) == 2:
            ea = label(inner[0])
            eb = label(inner[1])
            components_of[s.get('n', -1)] = (root_mode, ea, eb)
        else:
            components_of[s.get('n', -1)] = (root_mode, label(inner), '?')

    print('=== Boss 2-leaf phylo composition: tree_AB_binary_jc ===')
    print(f'N states = {len(states)}; expecting composition of root×edgeA×edgeB')

    # ---- project to root component (forget edge state) ----
    print('\n--- ROOT MODE TRANSITIONS (silent on edges) ---')
    root_transitions = {}  # (from_root_mode, to_root_mode) -> list of (lw)
    for s in states:
        ns = s.get('n')
        rs, ea, eb = components_of[ns]
        for t in s.get('trans', []):
            d = t['to']
            rd, ea_d, eb_d = components_of[d]
            out = t.get('out', '')
            w = eval_w(t.get('weight', 1), full)
            if w <= 0: continue
            # Only show transitions where edge A AND edge B are both unchanged
            # (these are "root-only" transitions in a clean composition)
            if ea == ea_d and eb == eb_d:
                root_transitions.setdefault((rs, rd, ea, eb), []).append((out, w))

    # Aggregate by (root mode pair) summed across edge configs
    summary = {}
    for (rs, rd, ea, eb), trans_list in root_transitions.items():
        for out, w in trans_list:
            key = (rs, rd, out)
            summary.setdefault(key, []).append((ea, eb, w))
    for (rs, rd, out), entries in sorted(summary.items()):
        sample = entries[0]
        wts = sorted(set([round(e[2], 6) for e in entries]))
        print(f'  {rs:7s} → {rd:7s}  out={out!r:5s}  weights={wts}  ({len(entries)} edge configs)')

    # ---- show the cond pair HMM for edge A (project onto rs=insert, eb fixed) ----
    print('\n--- EDGE-A COND-PAIR-HMM PROJECTION (rs=insert, eb=wait) ---')
    edge_a_states = sorted(set(ea for ns,(rs,ea,eb) in components_of.items() if rs == 'insert' and eb == 'wait'))
    print(f'  edge A states present: {edge_a_states}')
    # Print transitions out of each edge-A label
    by_ea = {}
    for s in states:
        ns = s.get('n'); rs, ea, eb = components_of[ns]
        if rs != 'insert' or eb != 'wait': continue
        for t in s.get('trans', []):
            d = t['to']; rd, ea_d, eb_d = components_of[d]
            out = t.get('out', '')
            w = eval_w(t.get('weight', 1), full)
            if w <= 0: continue
            if rd != 'insert' or eb_d != 'wait': continue
            by_ea.setdefault((ea, ea_d), []).append((out, w))
    for (es, ed), entries in sorted(by_ea.items()):
        sample = entries[0]
        outs = sorted(set([(out, round(w, 6)) for out, w in entries]))
        print(f'  edgeA: {es:7s} → {ed:7s}  emits/weights: {outs}')

    # ---- numerical: compute TKF probs and compare ----
    lam, mu, r = full['insRate'], full['delRate'], full['r']
    print('\n--- TKF92 probability identities (expected from LaTeX spec) ---')
    print(f'  λ={lam}, μ={mu}, r={r}')
    for edge in ('A', 'B'):
        t = full[f't[{edge}]']
        # TKF92 alpha, beta, gamma
        alpha = math.exp(-mu * t)
        if abs(lam - mu) < 1e-12:
            beta = (lam * t) / (1 + lam * t)
            gamma = 1 - beta
        else:
            beta = lam * (1 - math.exp((lam - mu) * t)) / (mu - lam * math.exp((lam - mu) * t))
            gamma = 1 - mu * beta / (lam * (1 - alpha))
        print(f'\n  Edge {edge} (t={t}):')
        print(f'    α = e^(-μt) = {alpha:.6f}')
        print(f'    β = {beta:.6f}')
        print(f'    γ = {gamma:.6f}')
        print(f'    α·(1-β)         = {alpha*(1-beta):.6f}')
        print(f'    β·(1-r)         = {beta*(1-r):.6f}')
        print(f'    γ·(1-r)         = {gamma*(1-r):.6f}')
        # boss-internal: print boss-resolved TKF probs
        # In boss naming: tStaMatch ≈ α(1-β)(1-γ), but we need the actual mapping
        boss_keys = [
            f'tStaMat[{edge}]', f'tStaIns[{edge}]', f'tStaDel[{edge}]', f'tStaFin[{edge}]',
            f'tMatMat[{edge}]', f'tMatIns[{edge}]', f'tMatDel[{edge}]', f'tMatFin[{edge}]',
            f'tHldHld[{edge}]', f'tHldMat[{edge}]', f'tHldIns[{edge}]', f'tHldDel[{edge}]', f'tHldFin[{edge}]',
            f'tInsIns[{edge}]', f'tInsMat[{edge}]', f'tInsDel[{edge}]', f'tInsFin[{edge}]',
            f'tDelIns[{edge}]', f'tDelMat[{edge}]', f'tDelDel[{edge}]', f'tDelFin[{edge}]',
            f'pDescendants[{edge}]', f'pNoDescendants[{edge}]',
            f'pDeletion[{edge}]', f'pNoDeletion[{edge}]',
            f'pInsertion[{edge}]', f'pNoInsertion[{edge}]',
        ]
        boss_out = {}
        for k in boss_keys:
            if k in full:
                boss_out[k] = full[k]
        # Print row-by-row outgoing-state distribution from each "from" state
        for from_state in ('Sta', 'Mat', 'Hld', 'Ins', 'Del'):
            row = {}
            for to_state in ('Mat', 'Ins', 'Del', 'Hld', 'Fin'):
                key = f't{from_state}{to_state}[{edge}]'
                if key in full:
                    row[to_state] = full[key]
            if row:
                total = sum(row.values())
                print(f'    from {from_state:3s}: ' + ' '.join(f'{k}={v:.4f}' for k, v in row.items()) + f'   Σ={total:.4f}')


if __name__ == '__main__':
    sys.exit(main() or 0)
