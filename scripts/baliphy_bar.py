import re, sys
def leaves_and_clades(nwk):
    # hand-rolled Newick → list of clades (frozenset of leaf names), nontrivial only
    nwk = nwk.strip().rstrip(';')
    pos = 0; clades = []; allleaves = set()
    def parse():
        nonlocal pos
        if nwk[pos] == '(':
            pos += 1; members = set()
            while True:
                members |= parse()
                if nwk[pos] == ',': pos += 1; continue
                if nwk[pos] == ')': pos += 1; break
            # consume optional internal label + :branchlen
            while pos < len(nwk) and nwk[pos] not in ',()': pos += 1
            clades.append(frozenset(members)); return members
        else:
            m = re.match(r"('[^']*'|[^,()\:]+)(:[^,()]+)?", nwk[pos:])
            tok = m.group(1).strip("'"); pos += m.end()
            allleaves.add(tok); return {tok}
    parse()
    return allleaves, clades
def biparts(nwk):
    allL, clades = leaves_and_clades(nwk)
    N = len(allL); bp = set()
    for c in clades:
        if 2 <= len(c) <= N-2:
            side = c if len(c) <= N-len(c) else frozenset(allL-c)
            bp.add(side if min(side) < min(allL-side) else frozenset(allL-c))  # canonical
    return N, frozenset(bp)
lines = [l for l in open(sys.argv[1]) if l.strip() and '(' in l]
sets=[]; N=0
for l in lines:
    n, bp = biparts(l); N=n; sets.append(bp)
maxRF = 2*(N-3)
rf=[len(sets[i]^sets[i+1]) for i in range(len(sets)-1)]
uniq=len(set(sets))
import statistics
print(f"bali-phy C1.trees: N={N} leaves, {len(sets)} trees, {uniq} unique topologies")
print(f"  lag-1 RF: mean raw={statistics.mean(rf):.2f}  normalized={statistics.mean(rf)/maxRF:.3f}  (maxRF={maxRF})")
print(f"  fraction of consecutive pairs with RF>0: {sum(1 for x in rf if x>0)/len(rf):.3f}")
