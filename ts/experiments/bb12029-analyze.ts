/**
 * Analyze a BB12029 MCMC run: log-likelihood climb (burn-in), per-move
 * acceptance + topology RF-jump (from --diagnostics-json), and topology
 * diversity over the sampled trees (distinct unrooted topologies + per-sample
 * changes).  Self-contained Newick→bipartition signature (no codebase coupling).
 *
 * Usage: npx tsx ts/experiments/bb12029-analyze.ts <dir>
 *   expects <dir>/trace.tsv, <dir>/diag.json, <dir>/samples.stk
 */
import * as fs from 'fs';

const DIR = process.argv[2] ?? '/tmp/bb12029-vit';

// ---- 1. logL trajectory ----
function analyzeTrace(): void {
  const path = `${DIR}/trace.tsv`;
  if (!fs.existsSync(path)) { console.log('no trace.tsv'); return; }
  const lines = fs.readFileSync(path, 'utf8').trim().split('\n');
  if (lines.length < 2) { console.log(`trace: ${lines.length - 1} data rows (run just started)`); return; }
  const hdr = lines[0].split('\t');
  const li = hdr.indexOf('log_likelihood'), wi = hdr.indexOf('wall_clock_ms'), ii = hdr.indexOf('iteration');
  const rows = lines.slice(1).map(l => l.split('\t'));
  const ll = rows.map(r => parseFloat(r[li]));
  const wall = rows.map(r => parseFloat(r[wi]));
  const iters = rows.map(r => parseInt(r[ii], 10));
  const n = ll.length;
  const maxLL = Math.max(...ll), maxIdx = ll.indexOf(maxLL);
  const target = maxLL - 5;
  const burnIdx = ll.findIndex(x => x >= target);
  const lastQ = ll.slice(Math.floor(n * 0.75));
  const lastQMean = lastQ.reduce((a, b) => a + b, 0) / lastQ.length;
  const totalWallS = (wall[n - 1] ?? 0) / 1000;
  console.log(`### logL trajectory (${n} samples, ${iters[n - 1]} iterations, ${totalWallS.toFixed(0)}s wall) ###`);
  console.log(`  initial=${ll[0].toFixed(1)}  max=${maxLL.toFixed(1)} @ sample ${maxIdx} (iter ${iters[maxIdx]}, ${(wall[maxIdx] / 1000).toFixed(0)}s)  final=${ll[n - 1].toFixed(1)}`);
  console.log(`  reached (max−5)=${target.toFixed(1)} at sample ${burnIdx >= 0 ? burnIdx : 'NEVER'}${burnIdx >= 0 ? ` (iter ${iters[burnIdx]}, ${(wall[burnIdx] / 1000).toFixed(0)}s)` : ''}  → burn-in`);
  console.log(`  last-25% mean=${lastQMean.toFixed(1)} (plateau? |max−mean|=${(maxLL - lastQMean).toFixed(1)})`);
  console.log(`  per-iteration wall: ${(totalWallS / iters[n - 1]).toFixed(1)} s/iter`);
  // sparse trajectory print
  const step = Math.max(1, Math.floor(n / 20));
  const traj: string[] = [];
  for (let k = 0; k < n; k += step) traj.push(`${(wall[k] / 1000).toFixed(0)}s:${ll[k].toFixed(0)}`);
  console.log(`  trajectory: ${traj.join('  ')}`);
}

// ---- 2. per-move diagnostics ----
function analyzeDiag(): void {
  const path = `${DIR}/diag.json`;
  if (!fs.existsSync(path)) { console.log('\nno diag.json yet (written at run end)'); return; }
  const d = JSON.parse(fs.readFileSync(path, 'utf8'));
  console.log(`\n### per-move profile (from --diagnostics-json) ###`);
  const moves = d.perMove ?? d.moves ?? d;
  const entries = Array.isArray(moves) ? moves : Object.entries(moves).map(([k, v]) => ({ move: k, ...(v as object) }));
  for (const m of entries) {
    const name = m.move ?? m.moveType ?? m.name ?? '?';
    const att = m.attempts ?? m.proposed ?? m.n ?? '?';
    const acc = m.accepts ?? m.accepted ?? '?';
    const rate = m.acceptanceRate ?? m.acceptRate ?? (typeof att === 'number' && typeof acc === 'number' && att > 0 ? acc / att : undefined);
    const rf = m.rfJump ?? m.topologyRfJump ?? m.meanRfJump ?? m.rfPerSecond ?? undefined;
    console.log(`  ${String(name).padEnd(20)} attempts=${att} accepts=${acc} rate=${rate !== undefined ? (rate as number).toFixed(3) : '?'}${rf !== undefined ? `  RF-jump=${rf}` : ''}`);
  }
}

// ---- 3. topology diversity from sampled trees ----
function leafBipartitions(newick: string): Set<string> {
  // Parse the Newick into a nested structure, collect leaf-name sets per clade,
  // return the set of non-trivial bipartitions (sorted leaf list of the smaller side).
  const leaves: string[] = [];
  let pos = 0;
  const allLeaves = new Set<string>();
  interface Node { leaves: string[]; }
  function parse(): Node {
    if (newick[pos] === '(') {
      pos++; // consume (
      const children: Node[] = [];
      for (;;) {
        children.push(parse());
        if (newick[pos] === ',') { pos++; continue; }
        if (newick[pos] === ')') { pos++; break; }
      }
      // skip internal label + :branchlength
      while (pos < newick.length && !',()'.includes(newick[pos]) && newick[pos] !== ';') pos++;
      const merged: string[] = [];
      for (const c of children) merged.push(...c.leaves);
      // record this clade as a bipartition (non-trivial)
      if (merged.length >= 2) clades.push(merged.slice());
      return { leaves: merged };
    } else {
      // leaf: read name up to : , ) ;
      let name = '';
      while (pos < newick.length && !':,()'.includes(newick[pos]) && newick[pos] !== ';') { name += newick[pos]; pos++; }
      if (newick[pos] === ':') { while (pos < newick.length && !',()'.includes(newick[pos]) && newick[pos] !== ';') pos++; }
      leaves.push(name); allLeaves.add(name);
      return { leaves: [name] };
    }
  }
  const clades: string[][] = [];
  parse();
  const N = allLeaves.size;
  const sig = new Set<string>();
  for (const cl of clades) {
    if (cl.length <= 1 || cl.length >= N - 1) continue; // trivial
    // canonical side = the side NOT containing the lexicographically-first leaf
    const set = new Set(cl);
    const first = [...allLeaves].sort()[0];
    const side = set.has(first) ? [...allLeaves].filter(l => !set.has(l)) : cl.slice();
    sig.add(side.sort().join(','));
  }
  return sig;
}
function rf(a: Set<string>, b: Set<string>): number {
  let d = 0;
  for (const x of a) if (!b.has(x)) d++;
  for (const x of b) if (!a.has(x)) d++;
  return d;
}
function analyzeTopologies(): void {
  const path = `${DIR}/samples.stk`;
  if (!fs.existsSync(path)) { console.log('\nno samples.stk'); return; }
  const txt = fs.readFileSync(path, 'utf8');
  const trees = [...txt.matchAll(/#=GF\s+NH\s+(.+)/g)].map(m => m[1].trim());
  if (trees.length === 0) { console.log('\nno trees in samples.stk yet'); return; }
  const sigs = trees.map(leafBipartitions);
  const seen = new Map<string, number>();
  const ids: number[] = [];
  for (const s of sigs) { const key = [...s].sort().join('|'); if (!seen.has(key)) seen.set(key, seen.size); ids.push(seen.get(key)!); }
  let changes = 0; const rfs: number[] = [];
  for (let k = 1; k < sigs.length; k++) { const d = rf(sigs[k - 1], sigs[k]); rfs.push(d); if (d > 0) changes++; }
  console.log(`\n### topology diversity (${trees.length} sampled trees) ###`);
  console.log(`  distinct unrooted topologies: ${seen.size}`);
  console.log(`  consecutive-sample topology CHANGES: ${changes} / ${sigs.length - 1}  (RF>0)`);
  console.log(`  topology-id sequence: ${ids.join('')}`);
  const maxRf = rfs.length ? Math.max(...rfs) : 0;
  console.log(`  max consecutive RF jump: ${maxRf} (of ${[...sigs[0]].length * 2} possible)`);
}

analyzeTrace();
analyzeDiag();
analyzeTopologies();
