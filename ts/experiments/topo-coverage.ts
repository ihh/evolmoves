/**
 * TOPOLOGY COVERAGE: compare the distinct tree topologies EvolMoves MCMC visits (across replicates) to the
 * topologies BAli-Phy visits (from the instrumented dumps' before/after trees).  Answers, at the chain level,
 * "which topologies does BAli-Phy reach that EvolMoves does not" — the reproducible mixing-gap demonstration.
 *
 * A topology is signed by its set of non-trivial leaf bipartitions (unrooted, branch-length-agnostic).
 *
 * Inputs:
 *   --evol <sto,...>   EvolMoves --samples Stockholm traces (one per replicate; each record's #=GF NH tree)
 *   --bp <dumpDir>     BAli-Phy dump dir (uses every move_*.{before,after}.tree as visited topologies)
 * Usage: EVOLMOVES_DISABLE_WGSL=1 npx tsx ts/experiments/topo-coverage.ts --evol a.sto,b.sto --bp /tmp/bp-spr-globins
 */
import * as fs from 'fs';
import { parseNewick, GetTreeNodes, parseBranch, degree, Tree } from '../tree';

const args = process.argv.slice(2);
const flag = (name: string, def: string) => { const i = args.indexOf(name); return i >= 0 ? (args[i + 1] ?? def) : def; };
const evolArg = flag('--evol', '');
const bpDir = flag('--bp', '/tmp/bp-spr-globins');

/** Signature = sorted non-trivial leaf bipartitions of an unrooted tree. `names[n]` = node n's label. */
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

function evolTopos(stoFile: string): string[] {
  const text = fs.readFileSync(stoFile, 'utf8');
  const records = text.split(/^\/\/$/m).map(s => s.trim()).filter(Boolean);
  const sigs: string[] = [];
  for (const rec of records) {
    const m = rec.match(/#=GF NH\s+(.+)/);
    if (!m) continue;
    try { const { tree, nodeNames } = parseNewick(m[1].trim().replace(/'/g, '')); sigs.push(topoSig(tree, nodeNames)); } catch { /* skip */ }
  }
  return sigs;
}
function bpTopos(dir: string): string[] {
  const files = fs.readdirSync(dir).filter(f => /\.(before|after)\.tree$/.test(f));
  const sigs: string[] = [];
  for (const f of files) { try { const nwk = fs.readFileSync(`${dir}/${f}`, 'utf8').trim().replace(/'/g, ''); const { tree, nodeNames } = parseNewick(nwk); sigs.push(topoSig(tree, nodeNames)); } catch { /* skip */ } }
  return sigs;
}

const evolFiles = evolArg.split(',').filter(Boolean);
const evolPerRep = evolFiles.map(f => new Set(evolTopos(f)));
const evolUnion = new Set<string>(); for (const s of evolPerRep) for (const t of s) evolUnion.add(t);
const bpAll = bpTopos(bpDir); const bpSet = new Set(bpAll);

console.log(`# topology coverage`);
evolFiles.forEach((f, i) => console.log(`# EvolMoves ${f.split('/').pop()}: ${evolPerRep[i].size} distinct topologies visited`));
console.log(`# EvolMoves UNION over ${evolFiles.length} replicates: ${evolUnion.size} distinct topologies`);
console.log(`# BAli-Phy dumps: ${bpSet.size} distinct topologies visited (${bpAll.length} before/after trees)`);
const bpNotEvol = [...bpSet].filter(t => !evolUnion.has(t));
const evolNotBp = [...evolUnion].filter(t => !bpSet.has(t));
console.log(`# BAli-Phy topologies EvolMoves NEVER reached: ${bpNotEvol.length}/${bpSet.size}`);
console.log(`# EvolMoves topologies not in the BAli-Phy dumps: ${evolNotBp.length}/${evolUnion.size}`);
// Are the EvolMoves replicates stuck on the START topology?
const startSig = bpTopos(bpDir).length ? topoSig(...(() => { const nwk = fs.readFileSync(`${bpDir}/move_0.before.tree`, 'utf8').trim().replace(/'/g, ''); const { tree, nodeNames } = parseNewick(nwk); return [tree, nodeNames] as [Tree, string[]]; })()) : '';
evolFiles.forEach((f, i) => { const onlyStart = evolPerRep[i].size === 1 && evolPerRep[i].has(startSig); console.log(`# ${f.split('/').pop()}: ${onlyStart ? 'STUCK on the start topology (0 topology moves accepted)' : `moved to ${evolPerRep[i].size} topologies`}`); });
