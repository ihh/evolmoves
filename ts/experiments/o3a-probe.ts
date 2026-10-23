/* O3A localization probe (scratch; delete after). scoreEdge (up-down peel) vs scoreCarriedEdgeSub (exact)
 * on a degenerate +I host. Run: npx tsx ts/experiments/o3a-probe.ts */
import '../wasm/node-preload';
import { parseTreeAndMSA, History } from '../history';
import { makeCarriedCLVScorer } from '../carried-clv';
import { scoreCarriedEdgeSub, enumerateAttachmentCandidates, OrientedCandidate } from '../mcmc-runner';
import { tkf92ParamsFromState, TKF92Params, TKF92IndelParams } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { GetTreeNodes, degree, parseBranch } from '../tree';
import { StateSlot } from '../state-slot';
import { runMCMC } from '../mcmc-runner';

const protAlpha: Alphabet = 'ACDEFGHIKLMNPQRSTVWY'.split('');
const INDEL: TKF92IndelParams = { lambda: 0.08, mu: 0.1, r: 0.4 };
function protGtr(): DenseRateMatrix {
  const m = new DenseRateMatrix(createDummyAlphabetMapping(protAlpha));
  for (let i = 0; i < 20; i++) for (let j = i + 1; j < 20; j++) { const v = 0.02 + ((i * 31 + j * 17) % 50) / 100; m.setRate(i, j, v); m.setRate(j, i, v); }
  m.setNegativeDiagonal(); return m;
}
const MSA8 = new Map([['A', 'MKV-LSTIC'], ['B', 'M-VALSTIC'], ['C', 'MKVALST-C'], ['D', 'MKVAL-TIC'],
  ['E', '-KVALSTIC'], ['F', 'MKVA-STIC'], ['G', 'MKVALSTI-'], ['H', 'MK-ALSTIC']]);
function gappedProt8(): History {
  return parseTreeAndMSA(
    '(((A:0.6,B:0.5)P:0.4,(C:0.9,D:0.3)Q:0.3)U:0.4,((E:0.5,F:0.6)R2:0.4,(G:0.8,H:0.7)S2:0.3)V:0.4)W;',
    MSA8, protAlpha).history;
}
// Degree-2 KNUCKLE Z (one parent V, one child R2) — the degenerate pass-through the chain produces.
function knuckleProt8(): History {
  return parseTreeAndMSA(
    '(((A:0.6,B:0.5)P:0.4,(C:0.9,D:0.3)Q:0.3)U:0.4,(((E:0.5,F:0.6)R2:0.4)Z:0.2,(G:0.8,H:0.7)S2:0.3)V:0.4)W;',
    MSA8, protAlpha).history;
}
const neighboursOf = (h: History, v: number): number[] => {
  const o: number[] = []; for (const bk of h.tree) { const [a, b] = parseBranch(bk); if (a === v) o.push(b); else if (b === v) o.push(a); } return o;
};

// Full both-present-combine dump: per-class (block) localization of scoreEdge vs exact on the diverging column.
async function pinBoth(base: History, j: number, x: number, l: number, n: number, params: TKF92Params) {
  const H = await import('../history'); const F = await import('../felsenstein');
  const RP = await import('../reattach-peel-probspace'); const CC = await import('../carried-clv');
  const MC = await import('../mcmc'); const M = await import('../msa'); const MU = await import('../mathutil');
  const { makeBranchKey: mbk } = await import('../tree');
  const sub = params.sub; const A = sub.getSize() - 1;
  const [historyJ, historyX, l_jx] = H.DeleteBranch(j, x, base);
  const nbrs: number[] = []; for (const bk of base.tree) { const [a, b] = parseBranch(bk); if (a === j && b !== x) nbrs.push(b); else if (b === j && a !== x) nbrs.push(a); }
  const [iA, kA] = nbrs;
  const [contracted] = H.MergeBranches(iA, j, kA, historyJ);
  const Tp = contracted.tree;
  const TpNodeSet = new Set<number>([...new Set<number>([...Tp].flatMap(parseBranch))].sort((a, b) => a - b));
  const xNodes = new Set<number>([...historyX.tree].flatMap(parseBranch)); if (historyX.tree.size === 0) xNodes.add(x);
  const rootTp = [...TpNodeSet].find((v) => degree(v, Tp) >= 2) ?? [...TpNodeSet].sort((a, b) => b - a)[0];
  const prefelsTp = F.precomputeFelsensteinParams(sub, contracted.branchLength, Tp, rootTp);
  const { logPi, blockMembers, invertedObservationMap: invMap, blockSize: bs } = prefelsTp as unknown as { logPi: number[]; blockMembers: number[][]; invertedObservationMap: Map<number, number[]>; blockSize: number };
  const parentOf = new Map<number, number>(); for (const [p, kids] of prefelsTp.parentToChildrenMap) for (const c of kids) parentOf.set(c, p);
  const logExpByEdge = new Map<number, number[][][]>();
  for (const [bk, m2] of prefelsTp.branchMatrixLogExponentials) logExpByEdge.set(bk, m2.map((mb: { toArray: () => unknown }) => mb.toArray() as number[][]));
  const prefelsX = historyX.tree.size === 0 ? undefined : F.precomputeFelsensteinParams(sub, historyX.branchLength, historyX.tree, x);
  const logP_pendant = CC.logExpMatrixBlocks(sub, l_jx);
  const nBlocks = (A + 1) / bs;
  const onesSV = () => ({ prob: new Float64Array(A + 1).fill(1), logScale: 0 });
  const zeros = () => new Array<number>(A + 1).fill(-Infinity);
  const peelX = (col: Map<number, number>, res: Map<number, number>): number[] => {
    if (prefelsX === undefined) { const obs = res.get(x); if (obs === undefined) return new Array<number>(A + 1).fill(0); const v = zeros(); for (const s of (invMap.get(obs) ?? [obs])) v[s] = 0; return v; }
    const xset = new Set(prefelsX.postorderNodes); const xCol = new Map<number, number>(); const xRes = new Map<number, number>();
    for (const [vn, p] of col) if (xset.has(vn)) xCol.set(vn, p); for (const [vn, s] of res) if (xset.has(vn)) xRes.set(vn, s);
    return F.computeFelsensteinMatrix(prefelsX, xCol, xRes)[x] ?? new Array<number>(A + 1).fill(0);
  };
  const l_ln = base.branchLength.get(mbk(l, n))!;
  const half = CC.logExpMatrixBlocks(sub, 0.5 * l_ln);
  const built = MC.buildCarriedHPrime(iA, j, x, l, n, base, 0.5 * l_ln, l_jx)!;
  const hp = built.h_prime; const m = built.m;
  const v = parentOf.get(l) === n ? l : n;
  const prefelsHp = F.precomputeFelsensteinParams(sub, hp.branchLength, hp.tree, m);
  const restrict = (col: M.MSAColumn, res: Map<number, number>, nodeSet: Set<number>) => {
    const c = new Map<number, number>(); const r = new Map<number, number>();
    for (const [vn, p] of col) if (nodeSet.has(vn)) c.set(vn, p); for (const [vn, s] of res) if (nodeSet.has(vn)) r.set(vn, s); return { col: c, res: r };
  };
  const blk = (vec: number[], b: number) => MU.logSumExp(vec.slice(b * bs, (b + 1) * bs));
  // Find diverging both-present column.
  let worst = { ci: -1, diff: 0, peel: 0, exact: 0 };
  const cols = H.BuildMSA(hp);
  for (let ci = 0; ci < cols.length; ci++) {
    const col = cols[ci]; const present = M.ColumnNodes(col); const res = M.ColumnResidues(col, hp.seqs);
    const hasTp = [...present].some((v2) => TpNodeSet.has(v2)); const hasX = [...present].some((v2) => xNodes.has(v2));
    if (!hasTp || !hasX) continue;
    const { col: cTp, res: rTp } = restrict(col, res, TpNodeSet);
    const { down, probExpMap } = RP.insideProbspace(prefelsTp, cTp, rTp, logExpByEdge, A, bs);
    const restAtP = RP.outsideProbspaceRestAtP(down, prefelsTp, probExpMap, logExpByEdge, rootTp, A, bs, undefined);
    const downMsg = RP.pullUpScaledVec(half, down.get(v) ?? onesSV(), blockMembers, A, bs);
    const restMsg = RP.pullUpScaledVec(half, restAtP.get(v) ?? onesSV(), blockMembers, A, bs);
    const xMsg = CC.pullUp(logP_pendant, peelX(col, res), blockMembers, A, bs);
    const terms: number[] = []; for (let s = 0; s <= A; s++) terms.push(logPi[s] + downMsg[s] + restMsg[s] + xMsg[s]);
    const peel = MU.logSumExp(terms);
    const exact = F.ColumnLogProb(res, col, hp.tree, prefelsHp, m);
    if (Number.isFinite(peel) && Number.isFinite(exact) && Math.abs(peel - exact) > worst.diff) worst = { ci, diff: Math.abs(peel - exact), peel, exact };
  }
  console.log(`  [pinBoth] m=${m} v=${v} rootTp=${rootTp} nBlocks=${nBlocks} bs=${bs}  worst both-present col ${worst.ci}: peel=${worst.peel.toFixed(6)} exact=${worst.exact.toFixed(6)} diff=${worst.diff.toExponential(3)}`);
  if (worst.ci < 0) return;
  // Dump the diverging column per-class.
  const col = cols[worst.ci]; const res = M.ColumnResidues(col, hp.seqs); const present = M.ColumnNodes(col);
  const { col: cTp, res: rTp } = restrict(col, res, TpNodeSet);
  const { down, probExpMap } = RP.insideProbspace(prefelsTp, cTp, rTp, logExpByEdge, A, bs);
  const restAtP = RP.outsideProbspaceRestAtP(down, prefelsTp, probExpMap, logExpByEdge, rootTp, A, bs, undefined);
  const downMsg = RP.pullUpScaledVec(half, down.get(v) ?? onesSV(), blockMembers, A, bs);
  const restMsg = RP.pullUpScaledVec(half, restAtP.get(v) ?? onesSV(), blockMembers, A, bs);
  const xMsg = CC.pullUp(logP_pendant, peelX(col, res), blockMembers, A, bs);
  const exactCLVatM = F.computeFelsensteinMatrix(prefelsHp, col, res)[m];
  console.log(`  diverging col present=${[...present].sort((a, b) => a - b).join(',')}  (T′ present=${[...cTp.keys()].sort((a, b) => a - b).join(',')}, x present=${[...present].filter((p) => xNodes.has(p)).join(',')})`);
  for (let b = 0; b < nBlocks; b++) {
    const peelM = downMsg.map((d, s) => d + restMsg[s] + xMsg[s]);
    console.log(`   block ${b}(${b === nBlocks - 1 && (prefelsTp as any).invariantBlock !== undefined ? 'inv?' : ''} states ${b * bs}..${(b + 1) * bs - 1}): peelCLVatM=${blk(peelM, b).toFixed(4)} exactCLVatM=${blk(exactCLVatM, b).toFixed(4)}  down[v]=${blk(RP.scaledVecToLog(down.get(v), A), b).toFixed(4)} restAtP[v]=${blk(RP.scaledVecToLog(restAtP.get(v), A), b).toFixed(4)} xMsg=${blk(xMsg, b).toFixed(4)}`);
  }
  // Is down[v] (inside) right? compare to exact inside at v in the CONTRACTED tree.
  const exactInsideV = F.computeFelsensteinMatrix(prefelsTp, cTp, rTp)[v];
  const dvLog = RP.scaledVecToLog(down.get(v), A);
  for (let b = 0; b < nBlocks; b++) console.log(`   inside@v block ${b}: upDown=${blk(dvLog, b).toFixed(6)} exact=${blk(exactInsideV, b).toFixed(6)} diff=${Math.abs(blk(dvLog, b) - blk(exactInsideV, b)).toExponential(2)}`);
  // Direct test of outsideProbspaceRestAtP: T′-only column prob via (inside[v] ⊙ restAtP[v]) vs exact ColumnLogProb(T′).
  const dv = RP.scaledVecToLog(down.get(v), A); const rv = RP.scaledVecToLog(restAtP.get(v), A);
  const tpAtV: number[] = []; for (let s = 0; s <= A; s++) tpAtV.push(logPi[s] + dv[s] + rv[s]);
  const tpExact = F.ColumnLogProb(rTp, cTp, Tp, prefelsTp, rootTp);
  console.log(`   T′-only col prob via inside[v]⊙restAtP[v] = ${MU.logSumExp(tpAtV).toFixed(6)}  vs exact ColumnLogProb(T′) = ${tpExact.toFixed(6)}  ⇒ outsideProbspaceRestAtP ${Math.abs(MU.logSumExp(tpAtV) - tpExact) > 1e-6 ? 'IS WRONG' : 'OK'}`);
  // Per-state invariant block (states bs..2bs-1): where do peelCLVatM and exactCLVatM diverge?
  const peelM = downMsg.map((d, s) => d + restMsg[s] + xMsg[s]);
  console.log(`   per-state invariant block (s: logPi down[v] restAtP[v] xMsg | downMsg restMsg => peelCLVatM vs exactCLVatM):`);
  for (let s = bs; s <= A; s++) {
    if (peelM[s] === -Infinity && exactCLVatM[s] === -Infinity) continue;
    console.log(`    s=${s}: logPi=${logPi[s].toFixed(3)} dV=${dv[s].toFixed(2)} rV=${rv[s].toFixed(2)} xMsg=${xMsg[s].toFixed(2)} | downMsg=${downMsg[s].toFixed(2)} restMsg=${restMsg[s].toFixed(2)} => peel=${peelM[s].toFixed(3)} exact=${exactCLVatM[s].toFixed(3)} ${Math.abs(peelM[s] - exactCLVatM[s]) > 1e-6 ? '  <-- DIFF' : ''}`);
  }
  // Per-node down / restAtP / exact-inside, per block, over the whole contracted T′ (find the diffuse node).
  const exactInsideMat = F.computeFelsensteinMatrix(prefelsTp, cTp, rTp);
  console.log(`   per-node (node[inCol?,par]: down b0/b1 | exactInside b0/b1 | restAtP b0/b1):`);
  const kidsOf = (p: number) => prefelsTp.parentToChildrenMap.get(p) ?? [];
  for (const node of [...prefelsTp.postorderNodes]) {
    const d = RP.scaledVecToLog(down.get(node), A); const r = RP.scaledVecToLog(restAtP.get(node), A); const e = exactInsideMat[node] ?? zeros();
    const kids = kidsOf(node); const absentKids = kids.filter((c) => !cTp.has(c)); const presentKidDesc = absentKids.filter((c) => [...cTp.keys()].some((pn) => { let z: number | undefined = pn; while (z !== undefined && z !== node) { if (z === c) return true; z = parentOf.get(z); } return false; }));
    const flag = Math.abs(blk(d, 0) - blk(e, 0)) > 1e-6 || Math.abs(blk(d, 1) - blk(e, 1)) > 1e-6;
    console.log(`     ${node}[${cTp.has(node) ? (rTp.has(node) ? 'res' + rTp.get(node) : 'P-empty') : 'absent'},par=${parentOf.get(node) ?? '-'},kids=${kids.join('/')},absentKids=${absentKids.join('/')}${presentKidDesc.length ? ',ORPHANS-BEHIND='+presentKidDesc.join('/') : ''}]: down ${blk(d, 0).toFixed(2)}/${blk(d, 1).toFixed(2)} | exIn ${blk(e, 0).toFixed(2)}/${blk(e, 1).toFixed(2)} | rest ${blk(r, 0).toFixed(2)}/${blk(r, 1).toFixed(2)}${flag ? '  <-- down DIFF' : ''}`);
  }
  // RAW variable-block (0..19) at node 12: up-down down vs exact inside — is the −∞ real?
  for (const node of [12, 2]) {
    if (!cTp.has(node)) continue;
    const d = RP.scaledVecToLog(down.get(node), A); const e = exactInsideMat[node];
    const dd = Array.from({ length: bs }, (_, s) => d[s] === -Infinity ? '-inf' : d[s].toFixed(2)).join(' ');
    const ee = Array.from({ length: bs }, (_, s) => e[s] === -Infinity ? '-inf' : e[s].toFixed(2)).join(' ');
    console.log(`   node ${node} var-block down: ${dd}`);
    console.log(`   node ${node} var-block exIn: ${ee}`);
  }
  // present-in-T′ nodes whose parent toward rootTp is ABSENT (orphan test):
  const absentParentPresent = [...cTp.keys()].filter((pn) => { const par = parentOf.get(pn); return par !== undefined && !cTp.has(par) && par !== rootTp; });
  console.log(`   T′-present nodes with ABSENT parent (orphan candidates): ${absentParentPresent.join(',')}; v=${v} parent(v)=${parentOf.get(v)} v-in-col=${cTp.has(v)}`);
  // DECISIVE: is the invariant-block (last block) edge matrix IDENTITY (diag 0, off -inf) or a regular matrix?
  console.log(`   invariant-block (last block) edge matrices [expect log-IDENTITY if rate-0]:`);
  for (const [a, b] of [[12, 0], [12, 10], [2, 12]] as [number, number][]) {
    const blocks = logExpByEdge.get(mbk(a, b)); if (!blocks) { console.log(`     edge ${a}-${b}: (none)`); continue; }
    const inv = blocks[nBlocks - 1];
    console.log(`     edge ${a}-${b}: invBlk diag[0,1,2]=${[0, 1, 2].map((i) => inv[i]?.[i]?.toFixed(3)).join(',')} off[(0,1),(0,2)]=${[inv[0]?.[1]?.toFixed(3), inv[0]?.[2]?.toFixed(3)].join(',')}`);
  }
  for (const node of [0, 10, 12]) {
    const d = RP.scaledVecToLog(down.get(node), A);
    const nz = Array.from({ length: bs }, (_, s) => s).filter((s) => d[bs + s] !== -Infinity).map((s) => `${s}:${d[bs + s].toFixed(2)}`);
    console.log(`     down[${node}] inv-block nonzero: ${nz.join(' ') || '(all -inf)'}`);
  }
}

// Isolate insideProbspace: on the CONTRACTED T′, does logSumExp_s(logPi[s]+down[rootTp][s]) == ColumnLogProb?
async function localizeInside(base: History, j: number, x: number, params: TKF92Params) {
  const { DeleteBranch, MergeBranches } = await import('../history');
  const { precomputeFelsensteinParams, ColumnLogProb } = await import('../felsenstein');
  const { insideProbspace, scaledVecToLog } = await import('../reattach-peel-probspace');
  const { logSumExp } = await import('../mathutil');
  const { ColumnNodes, ColumnResidues } = await import('../msa');
  const [historyJ, , ] = DeleteBranch(j, x, base);
  const nbrs: number[] = []; for (const bk of base.tree) { const [a, b] = parseBranch(bk); if (a === j && b !== x) nbrs.push(b); else if (b === j && a !== x) nbrs.push(a); }
  const [iA, kA] = nbrs;
  const [contracted] = MergeBranches(iA, j, kA, historyJ);
  const Tp = contracted.tree;
  const TpNodes = [...new Set<number>([...Tp].flatMap(parseBranch))].sort((a, b) => a - b);
  const rootTp = TpNodes.find((v) => degree(v, Tp) >= 2) ?? TpNodes[TpNodes.length - 1];
  const sub = params.sub; const A = sub.getSize() - 1;
  const prefels = precomputeFelsensteinParams(sub, contracted.branchLength, Tp, rootTp);
  const bs = (prefels as unknown as { blockSize: number }).blockSize;
  const logExpByEdge = new Map<number, number[][][]>();
  for (const [bk, m] of prefels.branchMatrixLogExponentials) logExpByEdge.set(bk, m.map((mb: { toArray: () => unknown }) => mb.toArray() as number[][]));
  const { logPi, blockMembers } = prefels;
  const deg2 = TpNodes.filter((v) => degree(v, Tp) === 2);
  console.log(`  [localizeInside] contracted T′ nodes=${TpNodes.length} rootTp=${rootTp} degree2=${deg2.join(',')} A=${A} bs=${bs} nBlocks=${(A + 1) / bs}`);
  let worstCol = -1, worstDiff = 0, worstExact = 0, worstPeel = 0;
  const msa = (await import('../history')).BuildMSA(contracted);
  for (let ci = 0; ci < msa.length; ci++) {
    const col = msa[ci]; const present = ColumnNodes(col); const res = ColumnResidues(col, contracted.seqs);
    const exact = ColumnLogProb(res, col, Tp, prefels, rootTp);
    const { down } = insideProbspace(prefels, col, res, logExpByEdge, A, bs);
    const dRoot = scaledVecToLog(down.get(rootTp), A);
    const terms: number[] = []; for (let s = 0; s <= A; s++) terms.push(logPi[s] + dRoot[s]);
    const peel = logSumExp(terms);
    const diff = Math.abs(exact - peel);
    if (Number.isFinite(exact) && Number.isFinite(peel) && diff > worstDiff) { worstDiff = diff; worstCol = ci; worstExact = exact; worstPeel = peel; }
    if (Number.isFinite(exact) && diff > 1e-6 && present.size > 1) {
      const deg2present = deg2.filter((v) => present.has(v));
      console.log(`  col ${ci}: exact=${exact.toFixed(6)} peelInside=${peel.toFixed(6)} diff=${diff.toExponential(3)} present-deg2=${deg2present.join(',')} presentCount=${present.size} present=${[...present].sort((a,b)=>a-b).join(',')}`);
    }
  }
  console.log(`  [localizeInside] worst contracted col ${worstCol}: exact=${worstExact.toFixed(6)} peelInside=${worstPeel.toFixed(6)} diff=${worstDiff.toExponential(3)}  ⇒ insideProbspace ${worstDiff > 1e-6 ? 'IS WRONG' : 'is OK (bug is in outside/combine)'}`);
}

async function scoreHistory(label: string, h0: History, params: TKF92Params): Promise<{ gap: number; j: number; x: number; l: number; n: number; i: number; peel: number; exact: number }> {
  let worst = { gap: 0, j: -1, x: -1, l: -1, n: -1, i: -1, peel: 0, exact: 0 };
  const internals = [...GetTreeNodes(h0.tree)].filter((v) => degree(v, h0.tree) >= 3).sort((a, b) => a - b);
  for (const j of internals) {
    const nbrs = neighboursOf(h0, j).sort((a, b) => a - b);
    for (const x of nbrs) {
      if (nbrs.filter((v) => v !== x).length !== 2) continue;
      let scorer; try { scorer = makeCarriedCLVScorer(h0, j, x, params); } catch { continue; }
      const cands: OrientedCandidate[] = enumerateAttachmentCandidates(h0.tree, j, x, nbrs, false);
      for (const c of cands) {
        const peel = scorer.scoreEdge(c.l, c.n);
        const exact = await scoreCarriedEdgeSub(params, h0, j, x, c.i, c.l, c.n, c.targetBranch);
        if (!Number.isFinite(peel) || !Number.isFinite(exact)) continue;
        const gap = Math.abs(peel - exact);
        if (gap > worst.gap) worst = { gap, j, x, l: c.l, n: c.n, i: c.i, peel, exact };
      }
    }
  }
  return worst;
}

async function run() {
  const rm = protGtr();
  const mk = (pInv: number, k: number, alpha: number): TKF92Params => {
    const extra = new Map<string, StateSlot>();
    if (pInv > 0) extra.set('rates.invariantFraction', { kind: 'RealArray', value: [pInv] });
    if (k > 1) { extra.set('rates.gammaAlpha', { kind: 'RealArray', value: [alpha] }); extra.set('rates.gammaK', { kind: 'RealArray', value: [k] }); }
    return tkf92ParamsFromState(extra, { sub: rm, indel: INDEL } as TKF92Params);
  };
  const pI = mk(0.2, 1, 0.5), pG = mk(0, 4, 0.5), pIG = mk(0.2, 4, 0.5);
  // Evolve degenerate histories with a cheap single-class alignBranch+reattachMtm chain; collect visited.
  const seen = new Map<string, History>();
  for (const seed of [11, 23, 42, 99, 137]) {
    await runMCMC(gappedProt8(), {
      seed, numIterations: 50, params: { sub: rm, indel: INDEL } as TKF92Params,
      moveWeights: { alignBranch: 2, reattachMtm: 2, branchSlide: 1 },
      thinning: 1, burnIn: 0, logScaleBound: 0.1, bandWidth: Infinity,
      reattachAttach: 'likelihood', reattachAttachBeta: 0.1, maxInternalSeqLenRatio: 2,
      skipSampledHistoriesStorage: true,
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      onProposal: (cur: any, prop: any) => {
        for (const h of [cur, prop]) if (h && h.tree) { const key = [...h.tree].sort((a: number, b: number) => a - b).join(',') + '|' + [...h.seqLen.entries()].sort().join(';'); if (!seen.has(key)) seen.set(key, h); }
      },
    } as any);
  }
  const hists = [...seen.values()];
  console.log(`collected ${hists.length} distinct evolved histories`);
  let worstI = { gap: 0 } as Awaited<ReturnType<typeof scoreHistory>>, worstG = { gap: 0 } as Awaited<ReturnType<typeof scoreHistory>>;
  let hi = -1;
  for (let k = 0; k < hists.length; k++) {
    const wI = await scoreHistory('+I', hists[k], pI);
    const wG = await scoreHistory('+Γ', hists[k], pG);
    if (wI.gap > worstI.gap) { worstI = wI; hi = k; }
    if (wG.gap > worstG.gap) worstG = wG;
  }
  console.log(`+I   worst over evolved: gap=${worstI.gap.toExponential(3)} peel=${worstI.peel} exact=${worstI.exact} (histIdx=${hi} j=${worstI.j} x=${worstI.x} l=${worstI.l} n=${worstI.n} i=${worstI.i})`);
  console.log(`+Γ   worst over evolved: gap=${worstG.gap.toExponential(3)} peel=${worstG.peel} exact=${worstG.exact}`);
  // Re-dump the worst +I history's degree-2 nodes + empty-seq nodes for localization.
  if (hi >= 0) {
    const h = hists[hi];
    console.log(`worst +I history: degree2=${[...GetTreeNodes(h.tree)].filter((v) => degree(v, h.tree) === 2).join(',')} emptySeq=${[...h.seqLen.entries()].filter(([, l]) => l === 0).map(([n]) => n).join(',')}`);
    await pinBoth(h, worstI.j, worstI.x, worstI.l, worstI.n, pI);
  }
}
run().catch((e) => { console.error(e); process.exit(1); });
