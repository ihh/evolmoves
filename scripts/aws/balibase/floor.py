import sys, re
# floor branch lengths in a warm.stk's #=GF NH tree to >= MINBL (TKF92 needs t>0)
src, minbl = sys.argv[1], float(sys.argv[2])
out = []
for line in open(src):
    if line.startswith('#=GF NH'):
        line = re.sub(r':([0-9]+\.?[0-9]*(?:[eE][-+]?[0-9]+)?)',
                      lambda m: ':' + repr(max(float(m.group(1)), minbl)), line)
    out.append(line)
open(src, 'w').write(''.join(out))   # in place
