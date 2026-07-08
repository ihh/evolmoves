/**
 * F2.12 branch-specific substitution parameters — the per-BRANCH generator-dispatch seam, with
 * BRANCH-SITE ω (codon dN/dS varying by branch-class) as the v1 worked example: the PAML
 * "two-ratio" branch model (a foreground branch/clade with its own ω, a background ω for the rest)
 * — detecting positive selection on SPECIFIC LINEAGES (a VOC stem, a host-shift branch; aBSREL /
 * BUSTED / PAML branch test).  This is NOT a per-column mixture (codon-site-ω): each BRANCH is
 * assigned to one of C ω-classes, and that class's GY94 generator supplies the branch's exp(Q·t)
 * matrix in the ORDINARY Felsenstein pruning.
 *
 * Route-A splice (no felsenstein.ts edit): build one `precomputeFelsensteinParams` per class Q, then
 * assemble a merged params object whose per-branch matrices are taken from the branch's assigned
 * class and whose class-INDEPENDENT fields (logPi, blockMembers, blockSize, the tree maps) come from
 * class 0.  That merge is EXACT because every GY94 class Q is a single dense irreducible 61-codon
 * matrix reversible w.r.t. the SAME codon frequencies π (`buildGY94RateMatrix` sets π from the same
 * `codonFreqs` for every ω): `getConnectedComponents()` returns ONE component, so blockSize=61 /
 * blockMembers=[0..60] / logPi=log π are all class-independent (ω changes only off-diagonal RATES).
 * The mixed-generator column likelihood is therefore ROOT-INDEPENDENT (the pulley principle holds
 * branch-by-branch under the shared π), the one correctness claim beyond the M0 reduction.
 *
 * CACHE LANDMINE (adversarial-verified): the per-branch prefels must be keyed by (class, length),
 * never length alone — two same-length branches in DIFFERENT ω-classes must NOT share a matrix.
 * Route A gives each class its OWN length-keyed `BranchExpCache` (a separate precompute call), so
 * they never collide; do NOT "optimise" by sharing one cache across the class calls.  The override's
 * column-LL fingerprint MUST include the ω-VECTOR (the per-class ω SLIDES — unlike codon-site-ω
 * whose grid is fixed), so an ω_c change on any class invalidates.
 *
 * v1 is the branch model (every SITE shares a branch's ω).  The full Yang-Nielsen (2002) /
 * Zhang-Nielsen-Yang (2005) BRANCH-SITE model (foreground branches let a FRACTION of sites have
 * ω>1 — a site×branch mixture) is a named later increment.  v1 is FIXED-TOPOLOGY for the κ map (the
 * branch→class assignment is derived from the clade once); alignment moves are fine (κ is
 * branch-keyed, not column-keyed), topology moves are a named increment (they re-key the branches).
 */
import { History } from '../history';
import { ChainState, StateSlot, LogTargetTerm, Operator, OperatorAdaptArgs, EffectClass, LikelihoodFactorOverride } from '../priors';
import { type Move } from '../moves/move';
import { paramSlideDescriptor, type MoveDescriptor } from '../moves/move-descriptor';
import { precomputeFelsensteinParams, ColumnLogProb, PrecomputedFelsensteinParams } from '../felsenstein';
import { ColumnResidues } from '../msa';
import { buildClusterContext } from '../cluster/cluster-likelihood';
import { DenseRateMatrix } from '../submat';
import { buildGY94RateMatrix, GammaPrior, logGammaDensity, N_SENSE_CODONS } from './goldman-yang';
import { resolveClades } from '../timetree/monophyly';
import { BranchKey, Node, Tree, mrca, Parent, Descendants, SubtreeBranches, makeBranchKey } from '../tree';
import { Real, RandomNumberGenerator , Util } from '../mathutil';

/** Length-C `[ω_0…ω_{C-1}]` — the per-branch-class dN/dS ratios (class 0 = background). */
export const BRANCH_SUB_CLASS_PARAMS_SLOT = 'branchSub.classParams';

export type BranchOmegaMode = 'stem' | 'clade';

/**
 * The foreground branch set for a clade: `stem` = just the single edge into the clade's MRCA;
 * `clade` = that stem PLUS every branch inside the clade subtree.  Uses `mrca`/`Parent`/
 * `Descendants`/`SubtreeBranches` (ROOT-DEPENDENT — always call with the same root the likelihood
 * uses).  A SINGLETON foreground (one leaf) is allowed (mrca of a singleton is the leaf ⇒ a terminal
 * branch test, the most common branch test).  Throws if the clade spans the whole tree in stem mode
 * (its MRCA is the root ⇒ no stem edge).
 */
export function foregroundBranchSet(leafSet: Set<Node>, tree: Tree, root: Node, mode: BranchOmegaMode): Set<BranchKey> {
    const fg = mrca(leafSet, tree, root);
    const parent = Parent(fg, tree, root);
    const out = new Set<BranchKey>();
    if (parent === null) {
        if (mode === 'stem') throw new Error('branch-omega: the foreground clade spans the whole tree (its MRCA is the root) — no stem edge in stem mode');
    } else {
        out.add(makeBranchKey(parent, fg));
    }
    if (mode === 'clade') {
        const cladeNodes = Descendants(fg, tree, root);
        cladeNodes.add(fg);
        for (const b of SubtreeBranches(cladeNodes, tree)) out.add(b);
    }
    return out;
}

/**
 * Build the merged Route-A Felsenstein params: one `precomputeFelsensteinParams` per class Q (each
 * with its OWN length-keyed cache — no cross-class collision), then take each branch's log-matrix
 * from its assigned class and every class-independent field from class 0.
 */
export function branchMaskedPrefels(gridQ: DenseRateMatrix[], history: History, root: Node, classOf: (b: BranchKey) => number): PrecomputedFelsensteinParams {
    const perClass = gridQ.map(Q => precomputeFelsensteinParams(Q, history.branchLength, history.tree, root));
    // Route-A validity guard: every class Q must be single-component (dense 61-codon) with the same π.
    for (let c = 1; c < perClass.length; c++) {
        if (perClass[c].blockSize !== perClass[0].blockSize) throw new Error('branch-omega: class generators disagree on block structure (Route A requires single-component dense codon generators)');
    }
    const bm = new Map(perClass[0].branchMatrixLogExponentials);   // class 0 for every branch, then override
    for (const b of history.branchLength.keys()) {
        const c = classOf(b as BranchKey);
        if (c !== 0) bm.set(b as BranchKey, perClass[c].branchMatrixLogExponentials.get(b as BranchKey)!);
    }
    return { ...perClass[0], branchMatrixLogExponentials: bm };
}

/**
 * The branch-model substitution factor: `Σ_columns ColumnLogProb(col | branch-masked prefels)`,
 * each branch scored under its class's GY94 generator.  Exported as the reference for the C=1 /
 * degenerate-2-class bit-checks and the DB-gate grid.
 */
export function computeLogSubBranchwise(history: History, classOf: (b: BranchKey) => number, gridQ: DenseRateMatrix[]): Real {
    const ctx = buildClusterContext(history);
    const merged = branchMaskedPrefels(gridQ, history, ctx.root, classOf);
    let sum = 0;
    for (const col of ctx.msa) sum += ColumnLogProb(ColumnResidues(col, history.seqs), col, history.tree, merged, ctx.root);
    return sum;
}

export interface BranchOmegaOpts {
    /** 61 codon equilibrium frequencies (from the `-m` model); default uniform. */
    codonFreqs?: Real[];
    /** Fixed ts/tv ratio κ (default 2). */
    kappa?: Real;
    /** Foreground taxon names (the clade whose branch/subtree is the non-background ω-class). */
    foregroundTaxa: string[];
    /** stem (single edge into the clade) or clade (the whole subtree + stem).  Default stem. */
    mode?: BranchOmegaMode;
    /** Initial per-class ω `[ω_bg, ω_fg, …]` (default `[0.4, 1.0]` — 2 classes). */
    initialOmegas?: Real[];
    /** Per-class ω Gamma prior (default {shape:1, rate:1}, mean 1). */
    omegaPrior?: GammaPrior;
    /** GY94 unit-rate normalisation (default true). */
    normalize?: boolean;
    /** Per-class slide move weight (default 1). */
    omegaWeight?: Real;
    /** Initial RW step σ (default 0.3; adapted in burn-in). */
    initialSigma?: Real;
}

function readClassOmegas(extra: Map<string, StateSlot>, fallback: Real[]): Real[] {
    const v = extra.get(BRANCH_SUB_CLASS_PARAMS_SLOT)?.value as number[] | undefined;
    return (v && v.length === fallback.length) ? v : fallback;
}
function stdNormal(rng: RandomNumberGenerator): Real {
    const u1 = Math.max(rng(), 1e-300), u2 = rng();
    return Math.sqrt(-2 * Util.log(u1)) * Util.cos(2 * Math.PI * u2);
}

/** Multiplicative log-space RW MH on ONE ω-class element of the classParams array. */
class ClassOmegaSlideOperator implements Move {
    readonly constraints = { preserves: [] };
    readonly effectClass: EffectClass[] = ['param'];
    readonly weight: Real;
    readonly kind = 'mh' as const;
    readonly name: string;
    readonly descriptor: MoveDescriptor;
    private logSigma: Real;
    private readonly targetRate = 0.44;
    constructor(private readonly classIndex: number, private readonly fallback: Real[], weight: Real, initialSigma: Real) {
        // No term-name prefix: the runner displays `${termName}.${op.name}` ⇒ `branchOmega.omegaSlide0`.
        this.name = `omegaSlide${classIndex}`;
        this.weight = weight; this.logSigma = Util.log(initialSigma);
        this.descriptor = paramSlideDescriptor({
            name: this.name, cliFlag: `--weight-${this.name}`, weightKey: `weight_${this.name}`, label: this.name,
            summary: `Multiplicative log-space random-walk Metropolis slide on ω-class ${classIndex} of the branch-ω classParams.`,
            owner: 'branchOmega', specRef: '\\secref{branchmodel}',
        });
    }
    /** Explicit adaptation state (the `logSigma` step size) — checkpoint-serializable, not buried in a closure. */
    serializeState(): { logSigma: number } { return { logSigma: this.logSigma }; }
    restoreState(state: unknown): void { this.logSigma = (state as { logSigma: number }).logSigma; }
    propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
        const cur = readClassOmegas(state.extra, this.fallback).slice();
        const x = cur[this.classIndex];
        const xNew = x * Util.exp(Util.exp(this.logSigma) * stdNormal(rng));
        cur[this.classIndex] = xNew;
        const patched = new Map(state.extra);
        patched.set(BRANCH_SUB_CLASS_PARAMS_SLOT, { kind: 'RealArray', value: cur });
        return { proposed: { history: state.history, extra: patched }, logHR: Util.log(xNew) - Util.log(x) };
    }
    adapt(args: OperatorAdaptArgs): void {
        if (!args.isBurnIn) return;
        this.logSigma += (1 / Math.sqrt(args.iter + 1)) * (args.acceptanceRate - this.targetRate);
    }
}

/** The branch-site ω (PAML two-ratio branch model) term (`\secref{branchmodel}`, F2.12 worked example). */
export function branchOmegaPrior(opts: BranchOmegaOpts): LogTargetTerm {
    const kappa = opts.kappa ?? 2;
    const normalize = opts.normalize ?? true;
    const codonFreqs = opts.codonFreqs ?? new Array(N_SENSE_CODONS).fill(1 / N_SENSE_CODONS);
    if (codonFreqs.length !== N_SENSE_CODONS) throw new Error(`branchOmegaPrior: expected ${N_SENSE_CODONS} codon frequencies, got ${codonFreqs.length}`);
    if (!opts.foregroundTaxa || opts.foregroundTaxa.length === 0) throw new Error('branchOmegaPrior: foregroundTaxa is required (the branch/clade under its own ω)');
    const mode: BranchOmegaMode = opts.mode ?? 'stem';
    const initialOmegas = opts.initialOmegas ?? [0.4, 1.0];
    const C = initialOmegas.length;
    if (!(C >= 1)) throw new Error('branchOmegaPrior: need >= 1 ω-class');
    for (const w of initialOmegas) if (!(w > 0) || !Number.isFinite(w)) throw new Error(`branchOmegaPrior: ω must be finite > 0, got ${w}`);
    const omegaPrior: GammaPrior = opts.omegaPrior ?? { shape: 1, rate: 1 };

    // κ map (branch → class) resolved ONCE from the clade, against the SAME root the likelihood uses
    // (ctx.root == computeLogSub root == nodes[last]).  Cached (fixed-topology v1).
    let fgSet: Set<BranchKey> | null = null;
    const classOf = (history: History, root: Node): ((b: BranchKey) => number) => {
        if (fgSet === null) {
            const leafSet = resolveClades([{ taxa: opts.foregroundTaxa }], history)[0];
            fgSet = foregroundBranchSet(leafSet, history.tree, root, mode);   // throws (whole-tree stem) at first eval
        }
        return (b: BranchKey) => (fgSet!.has(b) ? 1 : 0);
    };

    const subOverride: LikelihoodFactorOverride = async (history, _params, extra) => {
        const ctx = buildClusterContext(history);
        const omegas = readClassOmegas(extra, initialOmegas);
        for (const w of omegas) if (!(w > 0)) return -Infinity;
        const gridQ = omegas.map(w => buildGY94RateMatrix(w, kappa, codonFreqs, normalize));
        return computeLogSubBranchwise(history, classOf(history, ctx.root), gridQ);
    };

    const operators: Operator[] = [];
    for (let c = 0; c < C; c++) operators.push(new ClassOmegaSlideOperator(c, initialOmegas, opts.omegaWeight ?? 1, opts.initialSigma ?? 0.3));

    return {
        name: 'branchOmega',
        stateSchema: [{ slotName: BRANCH_SUB_CLASS_PARAMS_SLOT, kind: 'RealArray' }],
        requiredConstraints: {},
        logProb: (state: ChainState): Real => {
            const omegas = readClassOmegas(state.extra, initialOmegas);
            let lp = 0;
            for (const w of omegas) {
                if (!(w > 0) || !Number.isFinite(w)) return -Infinity;
                lp += logGammaDensity(w, omegaPrior);
            }
            return lp;
        },
        operators,
        likelihoodFactorOverrides: new Map([['substitution-felsenstein', subOverride]]),
        sampleInitial: (): Map<string, StateSlot> => new Map<string, StateSlot>([
            [BRANCH_SUB_CLASS_PARAMS_SLOT, { kind: 'RealArray', value: initialOmegas.slice() }],
        ]),
    };
}
