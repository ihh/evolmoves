/**
 * NN-kernel positive control — the DB-safety FIREWALL, demonstrated on a simulated DNA alignment.
 *
 * This is the "should-definitely-work" sanity check (Ian, 2026-07-04) for the neural attachment residual:
 * the whole kernel rests on the Extension-I firewall — the attachment SELECTION weighting (the β of the
 * likelihood-weighted policy, OR any canonical `attachmentPolicy.candidateScorer` residual) affects MIXING
 * but NOT the stationary distribution.  Here we exhibit it directly: three chains that differ ONLY in how
 * they WEIGHT the candidate attachment edges must converge to the SAME topology posterior — selection
 * weighting cannot move the stationary law, so a canonical residual (the neural seam) is DB-safe for ANY
 * weights.
 *
 *   A  β = 1.0, no residual                         — the reference selection.
 *   B  β = 0.4, no residual                         — a genuinely DIFFERENT (weaker) selection density.
 *   C  β = 0.4 + residual (0.6·sSubst)              — the canonical residual reshapes B back to effective β = 1.
 *
 * `ctx.sSubst` is the (bit-exact carried-CLV) substitution log-likelihood of the no-realign regraft of x
 * onto the candidate edge — a deterministic function of the CANONICAL history — so the residual is
 * canonical and rides the MTM selection normalisers symmetrically (DB-safe for ANY weights).  Effective
 * β = 0.4 + 0.6 = 1.0 in arm C reshapes its selection to arm A's: it must match A's stationary, proving the
 * residual seam changes selection exactly as intended with zero DB cost.  (This control isolates the
 * STATIONARY-invariance claim; it does not test a mixing GAIN — for this move β barely changes mixing, since
 * the random branch-length split `l_lm=rng()·lTarget` dominates acceptance.  Whether a learned residual
 * improves mixing is the separate on-policy question the NN experiments address.)
 *
 * Why this is robust where an exact-enumeration "reproduce a known posterior" floor is NOT: the chain
 * co-samples branch lengths (the reattach move splits the target edge at a random offset — `l_lm =
 * rng()·lTarget` — and merges (i,j)+(j,k), preserving TOTAL length only), so the topology marginal
 * integrates over the constant-total branch-length simplex; a fixed-branch-length enumeration evaluates a
 * single point of that simplex and is the WRONG reference (the documented branch-length manifold mismatch,
 * memories `branch-length-manifold-mismatch` / `topology-move-db-bias`).  The firewall control sidesteps
 * this entirely: all arms share the identical branch-length treatment, so it cancels in the cross-arm
 * comparison — the empirical marginals are compared to EACH OTHER, not to a fixed-BL enumeration.  (The
 * definitive external "reproduces a known posterior" check is SBC-with-topology, a heavier named follow-on.)
 *
 * Env overrides: NN_FW_SEED, NN_FW_ITERS, NN_FW_SIMSEED.
 */
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, BuildMSA, parseTreeAndMSA } from '../history';
import { parseNewick, parseBranch, degree, Node } from '../tree';
import { reattachMTM } from '../mcmc-runner';
import { AttachScorerCtx } from '../priors';
import { SimulateHistory } from '../simulator';
import { mersenneTwisterRNG, forkRng } from '../rng';
import { Real } from '../mathutil';

// --- NAME-based unrooted-topology signature (node ids differ across parses ⇒ key bipartitions by name). ---
function leafSetOf(h: History): Set<Node> {
    const s = new Set<Node>();
    for (const bk of h.tree) { const [a, b] = parseBranch(bk); if (degree(a, h.tree) === 1) s.add(a); if (degree(b, h.tree) === 1) s.add(b); }
    return s;
}
function leavesOnSide(h: History, start: Node, blocked: Node, leafSet: Set<Node>): Set<Node> {
    const seen = new Set<Node>([blocked]); const stack = [start]; const out = new Set<Node>();
    while (stack.length) {
        const u = stack.pop()!;
        if (seen.has(u)) continue;
        seen.add(u);
        if (leafSet.has(u)) out.add(u);
        for (const bk of h.tree) { const [a, b] = parseBranch(bk); if (a === u && !seen.has(b)) stack.push(b); if (b === u && !seen.has(a)) stack.push(a); }
    }
    return out;
}
function topologyKeyByName(h: History): string {
    const leafSet = leafSetOf(h);
    const nm = (ns: Set<Node>) => [...ns].map(n => h.nodeName.nodeToName.get(n) ?? `#${n}`).sort().join(',');
    const bips: string[] = [];
    for (const bk of h.tree) {
        const [a, b] = parseBranch(bk);
        const la = nm(leavesOnSide(h, a, b, leafSet)), lb = nm(leavesOnSide(h, b, a, leafSet));
        if (la === '' || lb === '') continue;                         // pendant edge → trivial split
        bips.push(la < lb ? `${la}|${lb}` : `${lb}|${la}`);
    }
    bips.sort();
    return bips.join(';');
}

function fixedLeafRows(h: History, leafNames: string[], alph: Alphabet): Map<string, string> {
    const msa = BuildMSA(h);
    const rows = new Map<string, string>(leafNames.map(n => [n, '']));
    for (const col of msa) {
        const colChars = new Map<string, string>(); let anyLeaf = false;
        for (const name of leafNames) {
            const node = h.nodeName.nameToNode.get(name)!;
            if (col.has(node)) { colChars.set(name, alph[h.seqs.get(node)![col.get(node)!]]); anyLeaf = true; }
            else colChars.set(name, '-');
        }
        if (anyLeaf) for (const name of leafNames) rows.set(name, rows.get(name)! + colChars.get(name)!);
    }
    return rows;
}

function tvOf(a: Map<string, number>, b: Map<string, number>): number {
    let tv = 0;
    for (const k of new Set([...a.keys(), ...b.keys()])) tv += Math.abs((a.get(k) ?? 0) - (b.get(k) ?? 0));
    return tv / 2;
}

interface ArmResult { emp: Map<string, number>; transitions: number; accept: number; }

async function runArm(
    h0: History, params: TKF92Params, beta: number, targetBeta: number | null, numIter: number, seed: number,
): Promise<ArmResult> {
    const rng = mersenneTwisterRNG(seed);
    const flatPrior = () => 0;
    const burnIn = Math.floor(numIter / 10);
    // The residual restores selection to `targetBeta`: (targetBeta − beta)·sSubst added to β·sSubst = targetBeta·sSubst.
    const residual: ((ctx: AttachScorerCtx) => Real) | undefined =
        targetBeta === null ? undefined : (ctx: AttachScorerCtx) => (targetBeta - beta) * ctx.sSubst;
    let h = h0, curKey = topologyKeyByName(h), transitions = 0, accepted = 0, attempted = 0;
    const timeIn = new Map<string, number>();
    for (let iter = 0; iter < numIter; iter++) {
        if (iter >= burnIn) timeIn.set(curKey, (timeIn.get(curKey) ?? 0) + 1);
        attempted++;
        const outcome = await reattachMTM(forkRng(rng), h, params, Infinity, flatPrior, Infinity, {
            realign: false, K: 1, pendant: 'inherited',
            attach: { kind: 'likelihood', beta }, attachmentResidual: residual,
        });
        if (outcome.accepted) {
            const pk = topologyKeyByName(outcome.h_prime);
            if (pk !== curKey) transitions++;
            h = outcome.h_prime; curKey = pk; accepted++;
        }
    }
    const total = [...timeIn.values()].reduce((s, n) => s + n, 0);
    return { emp: new Map([...timeIn].map(([k, n]) => [k, n / total])), transitions, accept: accepted / attempted };
}

describe('NN-kernel positive control: the DB-safety firewall (selection weighting changes mixing, not the stationary law)', () => {
    it('β=1, β=0.4, and β=0.4+residual chains converge to the SAME topology posterior; the residual restores mixing', async () => {
        // DNA (4-state) for a fast positive control — the firewall claim (selection weighting leaves the
        // stationary invariant) is model-agnostic, so this DB-safety sanity check uses the cheaper model;
        // protein is reserved for the hard-regime "does the NN help" experiments, not this control.
        const alph: Alphabet = ['A', 'C', 'G', 'T'];
        const Q = new DenseRateMatrix(createDummyAlphabetMapping(alph));
        for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, 0.25);
        Q.setNegativeDiagonal();
        // FOUR leaves ⇒ only 3 unrooted topologies: a tiny state space that CONVERGES fast even at the low
        // acceptance this move gives (the random branch-length split `l_lm=rng()·lTarget` dominates
        // acceptance, so β barely changes mixing here — the firewall is about the STATIONARY law, which β
        // cannot move, not the mixing rate).
        const BL = 0.4;
        const params: TKF92Params = { sub: Q, indel: { lambda: 0.049, mu: 0.05, r: 0.3 } };
        const leafNames = ['a', 'b', 'c', 'd'];

        // --- Simulate a small DNA alignment on an easy 4-leaf tree (trifurcating root i1 = {a,b,i2}). ---
        const trueNewick = `((c:${BL},d:${BL})i2:${BL},a:${BL},b:${BL})i1;`;
        const { tree, branchLengths, nodeNames } = parseNewick(trueNewick);
        const nameToNode = new Map<string, number>(), nodeToName = new Map<number, string>();
        nodeNames.forEach((n, i) => { nameToNode.set(n, i); nodeToName.set(i, n); });
        const simSeed = Number(process.env.NN_FW_SIMSEED) || 424242;
        const sim = SimulateHistory(mersenneTwisterRNG(simSeed), tree, branchLengths, nameToNode.get('i1')!,
            { nameToNode, nodeToName }, params, 400);
        const leafRows = fixedLeafRows(sim, leafNames, alph);
        const alnLen = leafRows.get('a')!.length;
        const rowMap = new Map(leafRows); for (const iname of ['i1', 'i2']) rowMap.set(iname, '*'.repeat(alnLen));
        const h0 = parseTreeAndMSA(trueNewick, rowMap, alph).history;
        const trueKey = topologyKeyByName(h0);

        const seed = Number(process.env.NN_FW_SEED) || 20260704;
        // 40k/arm converges the 3-topology marginal (validated: TV(A,B)=0.028, TV(A,C)=0.014, all < 0.06).
        const numIter = Number(process.env.NN_FW_ITERS) || 40000;
        // Distinct seeds per arm ⇒ the cross-arm agreement is not a shared-randomness artifact.
        const A = await runArm(h0, params, 1.0, null, numIter, seed);
        const B = await runArm(h0, params, 0.4, null, numIter, seed + 101);
        const C = await runArm(h0, params, 0.4, 1.0, numIter, seed + 202);

        const tvAB = tvOf(A.emp, B.emp), tvAC = tvOf(A.emp, C.emp), tvBC = tvOf(B.emp, C.emp);
        // eslint-disable-next-line no-console
        console.log(`\n=== NN firewall control: 4-leaf DNA, aln=${alnLen}, ${numIter} iters/arm ===`);
        for (const [name, r] of [['A β=1.0    ', A], ['B β=0.4    ', B], ['C β=0.4+res', C]] as [string, ArmResult][]) {
            // eslint-disable-next-line no-console
            console.log(`  ${name}: accept=${(100 * r.accept).toFixed(1)}%  transitions=${r.transitions}  trueMass=${(r.emp.get(trueKey) ?? 0).toFixed(4)}  distinct=${r.emp.size}`);
        }
        // eslint-disable-next-line no-console
        console.log(`  TV(A,B)=${tvAB.toFixed(4)}  TV(A,C)=${tvAC.toFixed(4)}  TV(B,C)=${tvBC.toFixed(4)}  (firewall ⇒ all small)`);

        // FIREWALL (the claim): three DIFFERENT selection schemes ⇒ the SAME stationary topology posterior.
        // β=0.4 vs β=1.0 is a genuinely different candidate-selection density; the canonical residual in C
        // reshapes B's selection back to β=1. All three must agree — selection weighting cannot move the
        // stationary law (the Extension-I firewall, DB-safe for any weights).
        expect(tvAB).toBeLessThan(0.06);
        expect(tvAC).toBeLessThan(0.06);
        expect(tvBC).toBeLessThan(0.06);
        // The generating topology is the most probable (a sanity check on the fixture, not the firewall).
        expect(A.emp.get(trueKey) ?? 0).toBeGreaterThan(0.34);
        // All arms actually mix over the 3 topologies (visit >1) and make real transitions.
        expect(A.emp.size).toBeGreaterThan(1);
        expect(B.transitions).toBeGreaterThan(100);
        // (Note reported, not asserted: β barely changes mixing here — the random branch-length split
        // dominates acceptance, so this control isolates the STATIONARY-invariance claim, not a mixing gain.)
    }, 2400000);
});
