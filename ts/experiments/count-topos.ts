import { parseNewick, GetTreeNodes, parseBranch, degree, Tree } from '/home/yam/evolmoves/ts/tree';
import * as fs from 'fs';
function topoSig(tree: Tree, names: string[]): string {
  const leaf = new Set<number>(); for (const n of GetTreeNodes(tree)) if (degree(n, tree) <= 1) leaf.add(n);
  const nm = (n: number) => names[n] ?? String(n);
  const reach = (s: number, b: number): Set<number> => { const o = new Set<number>(); const seen = new Set<number>([b]); const st = [s];
    while (st.length) { const v = st.pop()!; if (seen.has(v)) continue; seen.add(v); if (leaf.has(v)) o.add(v);
      for (const bk of tree) { const [a, c] = parseBranch(bk); if (a === v && !seen.has(c)) st.push(c); if (c === v && !seen.has(a)) st.push(a); } } return o; };
  const bips = new Set<string>();
  for (const bk of tree) { const [a, b] = parseBranch(bk); const la = [...reach(a, b)].map(nm).sort(), lb = [...reach(b, a)].map(nm).sort();
    if (la.length < 2 || lb.length < 2) continue; const sa = la.join(','), sb = lb.join(','); bips.add(sa < sb ? `${sa}|${sb}` : `${sb}|${sa}`); }
  return [...bips].sort().join('  ');
}
const file = process.argv[2], kind = process.argv[3]; // 'trees' (baliphy) or 'stk'
const text = fs.readFileSync(file, 'utf8');
const seen = new Set<string>(); let n = 0;
const re = kind === 'stk' ? /#=GF NH\s+(.+)/g : /(\([^\n]*;)/g;
for (const m of text.matchAll(re)) { const nwk = m[1].trim().replace(/'/g, ''); try { const { tree, nodeNames } = parseNewick(nwk); seen.add(topoSig(tree, nodeNames)); n++; } catch { /* skip */ } }
console.log(`${file}: ${n} trees parsed, ${seen.size} distinct topologies (proper bipartition sig)`);
